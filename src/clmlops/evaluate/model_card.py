"""Automatic Markdown model-card generator for registered model versions (T-7.5)."""

from __future__ import annotations

from pathlib import Path


def generate_model_card(
    version: str,
    week: str,
    manifest: dict,
    drift_report: dict,
    eval_report: dict,
    gate_result: dict,
    mlflow_run_id: str = "",
    out_dir: Path = Path("reports"),
) -> Path:
    """Write reports/model_card_<version>.md summarizing lineage, gates, metrics, and drift."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"model_card_{version}.md"

    decision = drift_report.get("decision", {})
    reasons = decision.get("reasons", [])
    sets = eval_report.get("sets", {})
    golden_per_class = sets.get("golden", {}).get("challenger", {}).get("per_class_map50_95", {})

    lines = [
        f"# Model Card: `yolo-detector@{version}`",
        "",
        "## Intended Use",
        "Real-time warehouse safety and operations object detection (`person`, `forklift`, `pallet`, `helmet`, `box`).",
        "",
        "## Lineage & Training Data",
        f"- **Week:** `{week}`",
        f"- **Data Version:** `{manifest.get('data_version', 'unregistered')}`",
        f"- **MLflow Run ID:** `{mlflow_run_id or 'local'}`",
        f"- **Counts:** new={manifest.get('n_new', 0)}, feedback={manifest.get('n_feedback', 0)}, replay={manifest.get('n_replay', 0)}",
        "",
        "## Drift Context Triggering Retrain",
        f"- **Severity:** `{decision.get('severity', 'unknown')}`",
        f"- **Action:** `{decision.get('action', 'unknown')}`",
        f"- **Reasons:** {'; '.join(reasons) if reasons else 'scheduled / manual'}",
        "",
        "## Promotion Gate Results",
        f"- **Overall:** {'PROMOTED' if gate_result.get('promote') else 'REJECTED'}",
        "",
        "| Gate | Pass | Detail |",
        "| :--- | :---: | :--- |",
    ]
    for chk in gate_result.get("checks", []):
        lines.append(f"| `{chk['gate']}` | {chk['pass']} | {chk['detail']} |")

    lines.extend(
        [
            "",
            "## Evaluation Set Metrics (Challenger vs. Champion)",
            "",
            "| Set | Champion mAP50-95 | Challenger mAP50-95 |",
            "| :--- | :---: | :---: |",
        ]
    )
    for sname, pair in sets.items():
        lines.append(
            f"| `{sname}` | {pair['champion'].get('map50_95', 0.0):.4f} | {pair['challenger'].get('map50_95', 0.0):.4f} |"
        )

    if golden_per_class:
        lines.extend(["", "## Golden Per-Class mAP50-95", "", "| Class | mAP50-95 |", "| :--- | :---: |"])
        for cls_name, val in sorted(golden_per_class.items()):
            lines.append(f"| `{cls_name}` | {val:.4f} |")

    lines.extend(
        [
            "",
            "## Known Limitations",
            "- Performance degrades under extreme lens occlusion or unseen camera angles until active-learning feedback is collected.",
            "- Nano detector tuned for 640px CPU inference (< 150 ms p95); very small distant objects (< 32x32 px) have lower recall.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n")
    return out_path
