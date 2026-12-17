"""FastAPI serving application with champion/shadow inference, metrics, and input sampling."""

from __future__ import annotations

import io
import json
import os
import random
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image
from prometheus_client import make_asgi_app

from clmlops.serve.metrics import BRIGHT, CLS, CONF, ERRS, LAT, NBOX, REQS, RollingAgreement


def to_dict(r) -> dict:
    """Convert an Ultralytics prediction result object to a JSON-serializable dict."""
    return {
        "xyxy": r.boxes.xyxy.tolist(),
        "cls": r.boxes.cls.int().tolist(),
        "conf": [round(float(c), 4) for c in r.boxes.conf.tolist()],
    }


def _persist_sampled_input(rid: str, raw_bytes: bytes, out: dict, sample_rate: float = 0.05) -> None:
    """Persist 5% of inputs plus any low-confidence or empty prediction for batch monitoring."""
    confs = out.get("conf", [])
    low_conf = not confs or min(confs) < 0.4
    if not (low_conf or random.random() < sample_rate):
        return
    sample_dir = Path(os.environ.get("SAMPLED_INPUTS_DIR", "logs/sampled_inputs"))
    sample_dir.mkdir(parents=True, exist_ok=True)
    (sample_dir / f"{rid}.jpg").write_bytes(raw_bytes)


def _load_yolo_if_exists(path_str: str):
    if path_str and Path(path_str).exists():
        from ultralytics import YOLO

        return YOLO(path_str)
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.environ.get("MODEL_PATH", "models/serving/best.pt")
    shadow_path = os.environ.get("SHADOW_PATH", "")
    if getattr(app.state, "champion", None) is None:
        app.state.champion = _load_yolo_if_exists(model_path)
    if getattr(app.state, "shadow", None) is None and shadow_path:
        app.state.shadow = _load_yolo_if_exists(shadow_path)
    pred_log_path = Path(os.environ.get("PRED_LOG", "logs/predictions.jsonl"))
    pred_log_path.parent.mkdir(parents=True, exist_ok=True)
    app.state.pred_log_path = pred_log_path
    app.state.rolling_agreement = RollingAgreement(maxlen=100)
    yield


app = FastAPI(title="cl-mlops YOLO Detector", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.get("/info")
def info() -> dict:
    """Report active model version, Git SHA, and whether shadow mode is enabled."""
    return {
        "model_version": os.environ.get("MODEL_VERSION", "v1.0.0"),
        "git_sha": os.environ.get("GIT_SHA", "unknown"),
        "shadow": getattr(app.state, "shadow", None) is not None,
    }


@app.post("/predict")
async def predict(file: UploadFile, conf: float = 0.25) -> dict:
    """Run champion inference (plus optional shadow), record Prometheus metrics, and log outputs."""
    model_version = os.environ.get("MODEL_VERSION", "v1.0.0")
    champion = getattr(app.state, "champion", None)
    if champion is None:
        ERRS.labels(model_version).inc()
        raise HTTPException(status_code=503, detail="Champion model weights not loaded")

    raw_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        ERRS.labels(model_version).inc()
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    BRIGHT.observe(float(np.asarray(img.convert("L")).mean()))
    t0 = time.perf_counter()
    r = champion.predict(img, conf=conf, verbose=False)[0]
    LAT.labels(model_version).observe(time.perf_counter() - t0)

    out = to_dict(r)
    REQS.labels(model_version).inc()
    NBOX.labels(model_version).observe(len(out["cls"]))
    names = getattr(champion, "names", {})
    for c, s in zip(out["cls"], out["conf"], strict=False):
        CONF.labels(model_version).observe(s)
        CLS.labels(model_version, str(names.get(c, c))).inc()

    rid = str(uuid.uuid4())
    record: dict = {"id": rid, "ts": time.time(), "model_version": model_version, **out}

    shadow = getattr(app.state, "shadow", None)
    if shadow is not None:
        s_out = to_dict(shadow.predict(img, conf=conf, verbose=False)[0])
        record["shadow"] = s_out
        rolling = getattr(app.state, "rolling_agreement", None)
        if rolling is not None:
            record["shadow_agreement"] = rolling.update(out, s_out)

    log_path = getattr(app.state, "pred_log_path", Path(os.environ.get("PRED_LOG", "logs/predictions.jsonl")))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    _persist_sampled_input(rid, raw_bytes, out)
    return {"id": rid, "model_version": model_version, **out}
