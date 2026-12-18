"""Push active-learning review batches with pre-annotations to Label Studio and export YOLO labels."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import requests

from clmlops.feedback.active_learning import select_for_review


def build_label_studio_task(
    image_path: Path,
    prediction: dict,
    names: dict[int, str] | None = None,
    img_width: int = 640,
    img_height: int = 640,
) -> dict:
    """Convert a prediction record into a Label Studio task with rectanglelabels pre-annotations."""
    results = []
    boxes = prediction.get("xyxy", [])
    classes = prediction.get("cls", [])
    confs = prediction.get("conf", [])
    for idx, (box, cls_id, score) in enumerate(zip(boxes, classes, confs, strict=False)):
        x1, y1, x2, y2 = box
        label_name = names.get(int(cls_id), f"class_{cls_id}") if names else f"class_{cls_id}"
        results.append(
            {
                "id": f"pred_{idx}",
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "value": {
                    "x": max(0.0, min(100.0, (x1 / max(1, img_width)) * 100.0)),
                    "y": max(0.0, min(100.0, (y1 / max(1, img_height)) * 100.0)),
                    "width": max(0.0, min(100.0, ((x2 - x1) / max(1, img_width)) * 100.0)),
                    "height": max(0.0, min(100.0, ((y2 - y1) / max(1, img_height)) * 100.0)),
                    "rectanglelabels": [label_name],
                },
                "score": float(score),
            }
        )
    return {
        "data": {"image": str(image_path), "id": prediction.get("id", image_path.stem)},
        "predictions": [{"model_version": prediction.get("model_version", "v1.0.0"), "result": results}],
    }


def push_review_batch(
    week: str,
    budget: int = 100,
    weeks_dir: Path = Path("data/raw/weeks"),
    pred_log: Path = Path("logs/predictions.jsonl"),
    out_dir: Path = Path("reports"),
) -> dict:
    """Select up to `budget` informative samples and push them to Label Studio (or save locally)."""
    week_imgs = sorted((weeks_dir / week / "images").glob("*")) if (weeks_dir / week / "images").exists() else []
    records: list[dict] = []
    if pred_log.exists():
        for line in pred_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    # Fallback when running offline without live API traffic logs
    if not records and week_imgs:
        records = [
            {"id": p.stem, "image_path": str(p), "cls": [], "xyxy": [], "conf": []}
            for p in week_imgs
        ]

    if not records:
        summary = {"week": week, "selected": 0, "pushed_to_label_studio": False, "tasks_file": None}
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"review_queue_{week}.json").write_text(json.dumps(summary, indent=2))
        return summary

    # Load cached embeddings if available, else deterministic feature proxy
    cache_emb = Path(f"data/cache/emb_yolo_{week}.npy")
    if cache_emb.exists():
        emb = np.load(cache_emb)
        if len(emb) != len(records):
            emb = np.resize(emb, (len(records), emb.shape[1]))
    else:
        rng = np.random.default_rng(42)
        emb = rng.normal(size=(len(records), 16))

    novelty = np.array([1.0 - max(r.get("conf") or [0.0]) for r in records], dtype=float)
    chosen_idx = select_for_review(records, emb, novelty, budget=budget)
    tasks = [
        build_label_studio_task(
            Path(records[i].get("image_path", week_imgs[i % len(week_imgs)] if week_imgs else f"{i}.jpg")),
            records[i],
        )
        for i in chosen_idx
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_file = out_dir / f"review_tasks_{week}.json"
    tasks_file.write_text(json.dumps(tasks, indent=2))

    pushed = False
    ls_url = os.environ.get("LABEL_STUDIO_URL", "").strip()
    ls_key = os.environ.get("LABEL_STUDIO_API_KEY", "").strip()
    ls_proj = os.environ.get("LABEL_STUDIO_PROJECT_ID", "").strip()
    if ls_url and ls_key and ls_proj:
        resp = requests.post(
            f"{ls_url.rstrip('/')}/api/projects/{ls_proj}/import",
            headers={"Authorization": f"Token {ls_key}"},
            json=tasks,
            timeout=15,
        )
        resp.raise_for_status()
        pushed = True

    summary = {
        "week": week,
        "selected": len(tasks),
        "pushed_to_label_studio": pushed,
        "tasks_file": str(tasks_file),
    }
    (out_dir / f"review_queue_{week}.json").write_text(json.dumps(summary, indent=2))
    return summary


def export_feedback_from_week(
    week: str,
    selected_stems: list[str] | None = None,
    weeks_dir: Path = Path("data/raw/weeks"),
    feedback_root: Path = Path("data/feedback"),
) -> Path:
    """Export reviewed/corrected ground-truth labels into data/feedback/<week>/ in YOLO format."""
    src_week = weeks_dir / week
    dest = feedback_root / week
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)

    imgs = sorted((src_week / "images").glob("*")) if (src_week / "images").exists() else []
    stem_set = set(selected_stems) if selected_stems else None
    for img in imgs:
        if stem_set is not None and img.stem not in stem_set:
            continue
        lbl = src_week / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(img, dest / "images" / img.name)
            shutil.copy2(lbl, dest / "labels" / lbl.name)
    return dest
