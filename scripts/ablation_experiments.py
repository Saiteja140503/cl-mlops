"""T-10.2 & T-10.4: Active-learning vs random ablation and forgetting (night-only vs night+replay)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from clmlops.data.build_dataset import build
from clmlops.evaluate.evaluate import evaluate_model
from clmlops.feedback.review_queue import export_feedback_from_week, push_review_batch
from clmlops.train import train_yolo


def run_forgetting_ablation(
    week: str,
    golden_yaml: str = "data/golden/dataset.yaml",
    night_yaml: str = "data/slices/night.yaml",
    params_path: Path = Path("params.yaml"),
) -> dict:
    """T-10.4: Compare night-only retrain (replay=0.0) vs night + replay (replay=0.3)."""
    params = yaml.safe_load(params_path.read_text())
    names = params["data"].get("class_names") or [f"class_{i}" for i in range(int(params["data"]["n_classes"]))]
    results = {}

    for label, ratio in (("night_only", 0.0), ("night_plus_replay", 0.3)):
        build(
            week=week,
            weeks_dir=Path("data/raw/weeks"),
            feedback_dir=Path("data/feedback"),
            out=Path("data/processed"),
            replay_ratio=ratio,
            val_fraction=float(params["data"]["val_fraction"]),
            seed=int(params["data"]["seed"]),
            names=names,
        )
        train_yolo.main(params_path=params_path)
        golden_res = evaluate_model("models/yolo-detector/best.pt", golden_yaml, include_per_image=False)
        night_res = evaluate_model("models/yolo-detector/best.pt", night_yaml, include_per_image=False)
        results[label] = {
            "golden_map50_95": golden_res["map50_95"],
            "night_map50_95": night_res["map50_95"],
        }
    return results


def run_active_learning_ablation(
    week: str,
    next_week: str,
    budget: int = 100,
    params_path: Path = Path("params.yaml"),
) -> dict:
    """T-10.2: Compare random 100-image selection vs active learning selection."""
    params = yaml.safe_load(params_path.read_text())
    names = params["data"].get("class_names") or [f"class_{i}" for i in range(int(params["data"]["n_classes"]))]
    week_imgs = sorted((Path("data/raw/weeks") / week / "images").glob("*"))
    rng = random.Random(int(params["data"]["seed"]))

    # 1. Random selection
    rand_stems = [p.stem for p in rng.sample(week_imgs, min(budget, len(week_imgs)))]
    export_feedback_from_week(week, selected_stems=rand_stems)
    build(
        week=next_week,
        weeks_dir=Path("data/raw/weeks"),
        feedback_dir=Path("data/feedback"),
        out=Path("data/processed"),
        replay_ratio=float(params["data"]["replay_ratio"]),
        val_fraction=float(params["data"]["val_fraction"]),
        seed=int(params["data"]["seed"]),
        names=names,
    )
    train_yolo.main(params_path=params_path)
    rand_eval = evaluate_model(
        "models/yolo-detector/best.pt", f"data/raw/weeks/{next_week}/test.yaml", include_per_image=False
    )

    # 2. Active learning selection
    summary = push_review_batch(week, budget=budget)
    tasks = json.loads(Path(summary["tasks_file"]).read_text()) if summary.get("tasks_file") else []
    al_stems = [Path(t["data"]["image"]).stem for t in tasks]
    export_feedback_from_week(week, selected_stems=al_stems)
    build(
        week=next_week,
        weeks_dir=Path("data/raw/weeks"),
        feedback_dir=Path("data/feedback"),
        out=Path("data/processed"),
        replay_ratio=float(params["data"]["replay_ratio"]),
        val_fraction=float(params["data"]["val_fraction"]),
        seed=int(params["data"]["seed"]),
        names=names,
    )
    train_yolo.main(params_path=params_path)
    al_eval = evaluate_model(
        "models/yolo-detector/best.pt", f"data/raw/weeks/{next_week}/test.yaml", include_per_image=False
    )

    return {
        "random_new_week_map50_95": rand_eval["map50_95"],
        "active_learning_new_week_map50_95": al_eval["map50_95"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Module 10 active-learning and forgetting ablations.")
    parser.add_argument("--week", default="2026-W49")
    parser.add_argument("--next-week", default="2026-W50")
    parser.add_argument("--budget", type=int, default=100)
    args = parser.parse_args()

    out = {
        "forgetting": run_forgetting_ablation(args.week),
        "active_learning": run_active_learning_ablation(args.week, args.next_week, budget=args.budget),
    }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/ablation_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
