"""Query MLflow for the week's best finished experiment and apply it via DVC."""

from __future__ import annotations

import subprocess
import sys

import mlflow


def best_experiment(week: str, metric: str = "metrics.val_map50_95") -> dict:
    """Return the highest-scoring finished run in yolo-detector for the given week."""
    runs = mlflow.search_runs(
        experiment_names=["yolo-detector"],
        filter_string=f"tags.week = '{week}' and attributes.status = 'FINISHED'",
        order_by=[f"{metric} DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError(f"no finished runs for {week}")
    r = runs.iloc[0]
    return {
        "run_id": r["run_id"],
        "dvc_exp": r.get("tags.dvc_exp_name", "workspace"),
        "val_map50_95": float(r[metric]),
        "duration_sec": float(r.get("metrics.duration_sec", 0.0) or 0.0),
    }


def total_compute_hours(week: str) -> float:
    """Sum compute hours spent on all runs for the given week (for T-6.3 budget check)."""
    runs = mlflow.search_runs(
        experiment_names=["yolo-detector"],
        filter_string=f"tags.week = '{week}'",
    )
    if runs.empty or "metrics.duration_sec" not in runs.columns:
        return 0.0
    return float(runs["metrics.duration_sec"].fillna(0.0).sum() / 3600.0)


if __name__ == "__main__":
    week_arg = sys.argv[1]
    best = best_experiment(week_arg)
    if best["dvc_exp"] and best["dvc_exp"] != "workspace":
        subprocess.run(["dvc", "exp", "apply", best["dvc_exp"]], check=True)
    print(best)
