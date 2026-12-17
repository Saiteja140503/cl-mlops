"""T-8.2: API contract tests verifying JSON schema, latency budget, and shadow agreement."""

from __future__ import annotations

import io
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from clmlops.serve.app import app


class _DummyBoxes:
    def __init__(self, xyxy, cls_ids, confs):
        self.xyxy = np.array(xyxy, dtype=float)
        self.cls = _DummyTensor(cls_ids)
        self.conf = np.array(confs, dtype=float)


class _DummyTensor:
    def __init__(self, data):
        self._arr = np.array(data, dtype=float)

    def int(self):
        return self

    def tolist(self):
        return [int(x) for x in self._arr.tolist()]


class _DummyYolo:
    names = {0: "person", 1: "forklift"}

    def __init__(self, boxes, cls_ids, confs):
        self._res = SimpleNamespace(boxes=_DummyBoxes(boxes, cls_ids, confs))

    def predict(self, _img, conf: float = 0.25, verbose: bool = False):
        return [self._res]


@pytest.mark.contract
def test_info_and_predict_contract(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MODEL_VERSION", "v1.1.0")
    monkeypatch.setenv("GIT_SHA", "abc1234")
    monkeypatch.setenv("PRED_LOG", str(tmp_path / "predictions.jsonl"))
    monkeypatch.setenv("SAMPLED_INPUTS_DIR", str(tmp_path / "sampled"))

    app.state.champion = _DummyYolo([[10, 10, 50, 50]], [0], [0.91])
    app.state.shadow = _DummyYolo([[12, 12, 50, 50]], [0], [0.88])

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 120, 120)).save(buf, format="JPEG")
    img_bytes = buf.getvalue()

    with TestClient(app) as client:
        info = client.get("/info")
        assert info.status_code == 200
        info_json = info.json()
        assert info_json == {"model_version": "v1.1.0", "git_sha": "abc1234", "shadow": True}

        t0 = time.perf_counter()
        pred = client.post("/predict", files={"file": ("test.jpg", img_bytes, "image/jpeg")})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert pred.status_code == 200
        data = pred.json()
        assert set(data.keys()) == {"id", "model_version", "xyxy", "cls", "conf"}
        assert data["cls"] == [0]
        assert elapsed_ms < 150.0

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "shadow_agreement" in metrics.text
