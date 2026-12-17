"""Drift decision policy: turns multi-layer signals into an actionable decision."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Decision:
    """Outcome of evaluating drift signals against configs/drift.yaml."""

    severity: str  # none | moderate | severe
    action: str    # skip | request_labels | retrain | escalate
    reasons: list[str]


def decide(r: dict, cfg: dict, n_labelled: int, weeks_since_retrain: int) -> Decision:
    """Map multi-layer drift measurements and label budget to a pipeline action."""
    reasons: list[str] = []
    score = 0
    emb = r.get("embeddings", {})
    prop = r.get("properties", {})
    pred = r.get("predictions", {})

    emb_cfg = cfg["layers"]["embeddings"]
    prop_cfg = cfg["layers"]["properties"]
    pred_cfg = cfg["layers"]["predictions"]

    if emb.get("mmd_p", 1.0) < emb_cfg["mmd_alpha"]:
        score += 1
        reasons.append(f"embedding MMD p={emb['mmd_p']:.4f}")
    if emb.get("auc", 0.5) >= emb_cfg["auc_severe"]:
        score += 2
        reasons.append(f"domain AUC {emb['auc']:.2f} (severe)")
    elif emb.get("auc", 0.5) >= emb_cfg["auc_moderate"]:
        score += 1
        reasons.append(f"domain AUC {emb['auc']:.2f}")

    drifted = [
        f"{k} PSI {v['psi']:.2f}"
        for k, v in prop.items()
        if v.get("drift") and v.get("psi", 0.0) >= prop_cfg["psi_moderate"]
    ]
    if drifted:
        score += 1
        reasons.append("image properties drifted: " + ", ".join(drifted))

    if pred.get("conf_ks_p", 1.0) < pred_cfg["ks_alpha"]:
        score += 1
        reasons.append("prediction confidence shifted")

    if pred.get("classes_js", 0.0) >= pred_cfg.get("js_moderate", 0.05):
        score += 1
        reasons.append(f"predicted class JS {pred['classes_js']:.3f}")

    severity = "none" if score == 0 else "moderate" if score <= 2 else "severe"
    scheduled = weeks_since_retrain >= cfg["policy"]["max_weeks_without_retrain"]
    enough = n_labelled >= cfg["policy"]["min_new_labelled_images"]

    if severity == "none" and not scheduled:
        action = "skip"
    elif not enough:
        action = "request_labels"
    elif severity == "severe" and score >= 4:
        action = "escalate"
    else:
        action = "retrain"

    if scheduled:
        reasons.append(f"scheduled: {weeks_since_retrain} weeks since last retrain")

    return Decision(severity=severity, action=action, reasons=reasons)
