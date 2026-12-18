"""Layer 3: prediction drift (confidence, box counts, predicted class mix)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

from clmlops.drift.stats import js_categorical


def prediction_profile(weights: str, paths: list[Path], conf: float = 0.1, chunk_size: int = 16) -> dict:
    """Run YOLO inference on unlabelled images in small chunks and summarize output distributions."""
    from ultralytics import YOLO

    model = YOLO(weights)
    confs: list[float] = []
    n_boxes: list[int] = []
    classes: Counter[int] = Counter()
    for i in range(0, len(paths), chunk_size):
        chunk = [str(p) for p in paths[i : i + chunk_size]]
        for r in model.predict(source=chunk, conf=conf, batch=8, stream=True, verbose=False):
            n_boxes.append(len(r.boxes))
            confs.extend(r.boxes.conf.tolist())
            classes.update(int(c) for c in r.boxes.cls.tolist())
    return {"conf": confs, "n_boxes": n_boxes, "classes": dict(classes)}


def compare_predictions(ref: dict, cur: dict) -> dict:
    """Compare reference vs current prediction profiles."""
    r_conf = np.asarray(ref.get("conf", []), dtype=float)
    c_conf = np.asarray(cur.get("conf", []), dtype=float)
    if len(r_conf) > 0 and len(c_conf) > 0:
        ks_stat, ks_p = ks_2samp(r_conf, c_conf)
    else:
        ks_stat, ks_p = 0.0, 1.0

    r_boxes = np.asarray(ref.get("n_boxes", []), dtype=float)
    c_boxes = np.asarray(cur.get("n_boxes", []), dtype=float)

    low_ref = float(((r_conf >= 0.1) & (r_conf <= 0.4)).mean()) if len(r_conf) else 0.0
    low_cur = float(((c_conf >= 0.1) & (c_conf <= 0.4)).mean()) if len(c_conf) else 0.0

    return {
        "conf_ks": float(ks_stat),
        "conf_ks_p": float(ks_p),
        "mean_conf_ref": float(r_conf.mean()) if len(r_conf) else 0.0,
        "mean_conf_cur": float(c_conf.mean()) if len(c_conf) else 0.0,
        "low_conf_share_ref": low_ref,
        "low_conf_share_cur": low_cur,
        "mean_boxes_ref": float(r_boxes.mean()) if len(r_boxes) else 0.0,
        "mean_boxes_cur": float(c_boxes.mean()) if len(c_boxes) else 0.0,
        "classes_js": js_categorical(ref.get("classes", {}), cur.get("classes", {})),
    }
