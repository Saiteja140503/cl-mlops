"""Prometheus metrics and rolling shadow-agreement computation for serving."""

from __future__ import annotations

from collections import deque

from prometheus_client import Counter, Gauge, Histogram

REQS = Counter("det_requests_total", "Total inference requests", ["model_version"])
ERRS = Counter("det_errors_total", "Total inference errors", ["model_version"])
LAT = Histogram(
    "det_latency_seconds",
    "Inference latency in seconds",
    ["model_version"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0, 2.0),
)
NBOX = Histogram(
    "det_boxes_per_image",
    "Number of predicted boxes per image",
    ["model_version"],
    buckets=(0, 1, 2, 3, 5, 8, 13, 21, 34),
)
CONF = Histogram(
    "det_confidence",
    "Predicted box confidence distribution",
    ["model_version"],
    buckets=[i / 10 for i in range(1, 11)],
)
BRIGHT = Histogram(
    "input_brightness",
    "Mean grey-level brightness of incoming images",
    buckets=list(range(0, 256, 16)),
)
CLS = Counter("det_class_total", "Predicted class counts", ["model_version", "cls"])
AGREE = Gauge("shadow_agreement", "Champion/shadow IoU-matched box F1 (rolling)")


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def iou_matched_f1(champ_out: dict, shadow_out: dict, iou_thr: float = 0.5) -> float:
    """Compute IoU-matched, class-consistent F1 between champion and shadow detections."""
    c_boxes = list(zip(champ_out.get("cls", []), champ_out.get("xyxy", []), strict=False))
    s_boxes = list(zip(shadow_out.get("cls", []), shadow_out.get("xyxy", []), strict=False))
    if not c_boxes and not s_boxes:
        return 1.0
    if not c_boxes or not s_boxes:
        return 0.0
    matched: set[int] = set()
    tp = 0
    for c_cls, c_xyxy in c_boxes:
        best_j, best_iou = -1, iou_thr
        for j, (s_cls, s_xyxy) in enumerate(s_boxes):
            if j in matched or c_cls != s_cls:
                continue
            iou = _box_iou(c_xyxy, s_xyxy)
            if iou >= best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matched.add(best_j)
            tp += 1
    prec = tp / len(s_boxes)
    rec = tp / len(c_boxes)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


class RollingAgreement:
    """Maintains a rolling window of champion/shadow F1 agreement and updates AGREE gauge."""

    def __init__(self, maxlen: int = 100):
        self.window: deque[float] = deque(maxlen=maxlen)

    def update(self, champ_out: dict, shadow_out: dict) -> float:
        f1 = iou_matched_f1(champ_out, shadow_out)
        self.window.append(f1)
        mean_val = sum(self.window) / len(self.window)
        AGREE.set(mean_val)
        return mean_val
