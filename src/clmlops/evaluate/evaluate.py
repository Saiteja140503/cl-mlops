"""Champion vs. challenger evaluator across golden, new-week, and critical slices."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import yaml


def _box_iou_matrix(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Compute pairwise IoU between xyxy box lists."""
    out: list[list[float]] = []
    for ax1, ay1, ax2, ay2 in a:
        row: list[float] = []
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        for bx1, by1, bx2, by2 in b:
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            union = area_a + area_b - inter
            row.append(inter / union if union > 0 else 0.0)
        out.append(row)
    return out


def _per_image_f1_scores(model, data_yaml: str, imgsz: int, iou_thr: float = 0.5) -> list[float]:
    """Compute per-image IoU-matched F1 scores for bootstrap CI on a dataset YAML."""
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(cfg["path"])
    val_rel = cfg.get("val", "images")
    img_dir = root / val_rel
    lbl_dir = img_dir.parent / "labels" if img_dir.name == "images" else root / "labels"
    imgs = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    scores: list[float] = []
    for p in imgs:
        lbl = lbl_dir / f"{p.stem}.txt"
        gt_boxes: list[tuple[int, list[float]]] = []
        res = model.predict(str(p), imgsz=imgsz, verbose=False)[0]
        h_img, w_img = res.orig_shape
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                    gt_boxes.append(
                        (
                            cls_id,
                            [
                                (xc - bw / 2) * w_img,
                                (yc - bh / 2) * h_img,
                                (xc + bw / 2) * w_img,
                                (yc + bh / 2) * h_img,
                            ],
                        )
                    )
        pred_boxes = list(zip(res.boxes.cls.int().tolist(), res.boxes.xyxy.tolist(), strict=False))
        if not gt_boxes and not pred_boxes:
            scores.append(1.0)
            continue
        if not gt_boxes or not pred_boxes:
            scores.append(0.0)
            continue
        matched_gt: set[int] = set()
        tp = 0
        iou_mat = _box_iou_matrix([b for _, b in pred_boxes], [b for _, b in gt_boxes])
        for pi, (p_cls, _) in enumerate(pred_boxes):
            best_gi, best_iou = -1, iou_thr
            for gi, (g_cls, _) in enumerate(gt_boxes):
                if gi in matched_gt or p_cls != g_cls:
                    continue
                if iou_mat[pi][gi] >= best_iou:
                    best_iou = iou_mat[pi][gi]
                    best_gi = gi
            if best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
        prec = tp / len(pred_boxes)
        rec = tp / len(gt_boxes)
        scores.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return scores


def evaluate_model(
    weights: str,
    data_yaml: str,
    imgsz: int = 640,
    device: str = "cpu",
    include_per_image: bool = True,
) -> dict:
    """Evaluate a YOLO checkpoint on a dataset YAML and return aggregate + per-class metrics."""
    from ultralytics import YOLO

    m = YOLO(weights)
    r = m.val(data=data_yaml, imgsz=imgsz, device=device, verbose=False, plots=False)
    per_class = {m.names[int(c)]: float(r.box.maps[int(c)]) for c in r.box.ap_class_index}
    out = {
        "map50_95": float(r.box.map),
        "map50": float(r.box.map50),
        "precision": float(r.box.mp),
        "recall": float(r.box.mr),
        "per_class_map50_95": per_class,
    }
    if include_per_image:
        out["per_image_scores"] = _per_image_f1_scores(m, data_yaml, imgsz=imgsz)
    return out


def latency_ms(
    weights: str,
    images: list[str],
    imgsz: int = 640,
    device: str = "cpu",
    warmup: int = 5,
) -> dict:
    """Measure p50 and p95 single-image inference latency in milliseconds."""
    from ultralytics import YOLO

    if not images:
        return {"p50": 0.0, "p95": 0.0}
    m = YOLO(weights)
    for im in images[:warmup]:
        m.predict(im, imgsz=imgsz, device=device, verbose=False)
    times: list[float] = []
    for im in images:
        t0 = time.perf_counter()
        m.predict(im, imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p95_idx = max(0, min(len(times) - 1, int(0.95 * len(times)) - 1))
    return {"p50": float(statistics.median(times)), "p95": float(times[p95_idx])}


def champion_vs_challenger(
    champ: str,
    chall: str,
    sets: dict[str, str],
    imgsz: int = 640,
    device: str = "cpu",
    latency_imgs: list[str] | None = None,
) -> dict:
    """Compare champion and challenger across all configured evaluation sets and latency."""
    report: dict = {"sets": {}, "latency": {}, "size_mb": {}}
    for name, yaml_path in sets.items():
        if not Path(yaml_path).exists():
            continue
        report["sets"][name] = {
            "champion": evaluate_model(champ, yaml_path, imgsz, device),
            "challenger": evaluate_model(chall, yaml_path, imgsz, device),
        }
    imgs = latency_imgs or []
    report["latency"] = {
        "champion": latency_ms(champ, imgs, imgsz, device),
        "challenger": latency_ms(chall, imgs, imgsz, device),
    }
    report["size_mb"] = {
        "champion": Path(champ).stat().st_size / 1e6,
        "challenger": Path(chall).stat().st_size / 1e6,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate candidate YOLO model on golden set.")
    parser.add_argument("--week", required=True)
    parser.add_argument("--weights", default="models/yolo-detector/best.pt")
    parser.add_argument("--golden", default="data/golden/dataset.yaml")
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    p = yaml.safe_load(args.params.read_text()) if args.params.exists() else {}
    imgsz = int(p.get("train", {}).get("imgsz", 640))
    device = str(p.get("train", {}).get("device", "cpu"))
    res = evaluate_model(args.weights, args.golden, imgsz=imgsz, device=device, include_per_image=False)
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/eval_{args.week}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
