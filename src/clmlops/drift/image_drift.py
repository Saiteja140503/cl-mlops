"""Assemble L1-L4 vision drift signals into reports/drift_<week>.json + Evidently HTML."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from clmlops.drift.embeddings import ImageEmbedder, YoloBackboneEmbedder, embed_with_cache
from clmlops.drift.image_props import image_properties
from clmlops.drift.policy import decide
from clmlops.drift.prediction_drift import compare_predictions, prediction_profile
from clmlops.drift.report import evidently_report
from clmlops.drift.stats import (
    domain_classifier_auc,
    js_categorical,
    ks_features,
    mmd_permutation_test,
    reduce_pca,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _week_images(week_dir: Path) -> list[Path]:
    img_dir = week_dir / "images"
    if not img_dir.exists():
        return []
    return [p for p in sorted(img_dir.glob("*")) if p.suffix.lower() in IMAGE_EXTS]


def _label_profile(week_dir: Path) -> dict:
    """Extract L4 true label distribution (class mix, box sizes, boxes per image)."""
    lbl_dir = week_dir / "labels"
    counts: Counter[int] = Counter()
    areas: list[float] = []
    boxes_per_img: list[float] = []
    if not lbl_dir.exists():
        return {"classes": {}, "areas": [], "boxes_per_img": []}
    for lbl in sorted(lbl_dir.glob("*.txt")):
        lines = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()]
        boxes_per_img.append(float(len(lines)))
        for parts in lines:
            if len(parts) == 5 and parts[0].isdigit():
                counts[int(parts[0])] += 1
                areas.append(float(parts[3]) * float(parts[4]))
    return {"classes": dict(counts), "areas": areas, "boxes_per_img": boxes_per_img}


def compute_image_drift(
    week: str,
    weeks_dir: Path = Path("data/raw/weeks"),
    cfg_path: Path = Path("configs/drift.yaml"),
    weights: str | None = None,
    embedder_kind: str = "yolo",
    cache_dir: Path = Path("data/cache"),
    out_json: Path | None = None,
    out_html: Path | None = None,
) -> dict:
    """Run L1-L4 drift detection for week against the prior reference window."""
    cfg = yaml.safe_load(cfg_path.read_text())
    ref_n = int(cfg.get("reference_window_weeks", 4))
    all_weeks = sorted(d for d in weeks_dir.iterdir() if d.is_dir() and d.name < week)
    ref_weeks = all_weeks[-ref_n:]

    cur_dir = weeks_dir / week
    cur_imgs = _week_images(cur_dir)
    ref_imgs = [p for wd in ref_weeks for p in _week_images(wd)]

    if not ref_imgs:
        report = {
            "week": week,
            "reference_weeks": [],
            "properties": {},
            "embeddings": {"mmd2": 0.0, "mmd_p": 1.0, "auc": 0.5},
            "predictions": {"conf_ks": 0.0, "conf_ks_p": 1.0, "classes_js": 0.0},
            "labels": {},
            "decision": {"severity": "none", "action": "skip", "reasons": ["initial baseline week"]},
        }
        if out_json:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2))
        if out_html:
            out_html.parent.mkdir(parents=True, exist_ok=True)
            out_html.write_text("<html><body><p>Initial baseline week; no reference window.</p></body></html>")
        return report

    # Layer 1: Image properties
    ref_props = image_properties(ref_imgs)
    cur_props = image_properties(cur_imgs)
    prop_report = ks_features(ref_props, cur_props, alpha=float(cfg["layers"]["properties"]["alpha"]))

    # Layer 2: Embeddings (YOLO backbone or CLIP), cached per week + PCA reduction
    champ_path = Path(weights) if weights else Path("models/champion/best.pt")
    if embedder_kind == "yolo" and champ_path.exists():
        embedder = YoloBackboneEmbedder(str(champ_path))
        prefix = "yolo"
    elif embedder_kind == "yolo":
        embedder = YoloBackboneEmbedder("yolo26n.pt")
        prefix = "yolo"
    else:
        embedder = ImageEmbedder()
        prefix = "clip"

    ref_embs_list = [
        embed_with_cache(_week_images(wd), cache_dir / f"emb_{prefix}_{wd.name}.npy", embedder)
        for wd in ref_weeks
        if _week_images(wd)
    ]
    ref_emb = np.concatenate(ref_embs_list, axis=0)
    cur_emb = embed_with_cache(cur_imgs, cache_dir / f"emb_{prefix}_{week}.npy", embedder)
    pca_dim = int(cfg["layers"]["embeddings"].get("pca_dim", 64))
    ref_pca, cur_pca = reduce_pca(ref_emb, cur_emb, n_components=pca_dim)
    mmd_res = mmd_permutation_test(ref_pca, cur_pca)
    auc = domain_classifier_auc(ref_pca, cur_pca)
    emb_report = {"mmd2": mmd_res["mmd2"], "mmd_p": mmd_res["p"], "auc": auc}

    # Layer 3: Prediction drift (if weights exist)
    pred_report: dict = {"conf_ks": 0.0, "conf_ks_p": 1.0, "classes_js": 0.0}
    w_path = champ_path if champ_path.exists() else Path("models/yolo-detector/best.pt")
    if w_path.exists():
        ref_prof = prediction_profile(str(w_path), ref_imgs)
        cur_prof = prediction_profile(str(w_path), cur_imgs)
        pred_report = compare_predictions(ref_prof, cur_prof)

    # Layer 4: Label drift (when labels exist)
    ref_lbl_classes: Counter[int] = Counter()
    ref_areas: list[float] = []
    ref_bpi: list[float] = []
    for wd in ref_weeks:
        lp = _label_profile(wd)
        ref_lbl_classes.update(lp["classes"])
        ref_areas.extend(lp["areas"])
        ref_bpi.extend(lp["boxes_per_img"])
    cur_lp = _label_profile(cur_dir)
    lbl_report = {
        "class_js": js_categorical(dict(ref_lbl_classes), cur_lp["classes"]),
        "box_stats": ks_features(
            {"box_area": ref_areas, "boxes_per_img": ref_bpi},
            {"box_area": cur_lp["areas"], "boxes_per_img": cur_lp["boxes_per_img"]},
        ),
    }

    manifest_path = cur_dir / "manifest.json"
    n_labelled = json.loads(manifest_path.read_text()).get("n_labelled", len(cur_imgs)) if manifest_path.exists() else len(cur_imgs)
    decision = decide(
        {"properties": prop_report, "embeddings": emb_report, "predictions": pred_report},
        cfg,
        n_labelled=n_labelled,
        weeks_since_retrain=len(all_weeks),
    )

    report = {
        "week": week,
        "reference_weeks": [wd.name for wd in ref_weeks],
        "embedder": prefix,
        "properties": prop_report,
        "embeddings": emb_report,
        "predictions": pred_report,
        "labels": lbl_report,
        "decision": {
            "severity": decision.severity,
            "action": decision.action,
            "reasons": decision.reasons,
        },
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    if out_html:
        evidently_report(ref_props, cur_props, out_html)

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run vision drift detection for a week.")
    parser.add_argument("--week", required=True)
    parser.add_argument("--weeks-dir", type=Path, default=Path("data/raw/weeks"))
    parser.add_argument("--config", type=Path, default=Path("configs/drift.yaml"))
    parser.add_argument("--weights", default=None)
    parser.add_argument("--embedder", choices=["yolo", "clip"], default="yolo")
    args = parser.parse_args()

    res = compute_image_drift(
        week=args.week,
        weeks_dir=args.weeks_dir,
        cfg_path=args.config,
        weights=args.weights,
        embedder_kind=args.embedder,
        out_json=Path(f"reports/drift_{args.week}.json"),
        out_html=Path(f"reports/drift_{args.week}.html"),
    )
    print(json.dumps(res["decision"], indent=2))
