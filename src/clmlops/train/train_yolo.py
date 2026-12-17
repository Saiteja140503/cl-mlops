"""Reproducible YOLO training script with full MLflow lineage and artifact logging."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from ultralytics import YOLO, settings

from clmlops.train.mlflow_utils import lineage_tags, sh

settings.update({"mlflow": False})  # log explicitly rather than via Ultralytics callback


def init_weights(t: dict) -> str:
    """Choose champion weights for warm-start or base pretrained weights."""
    champ = Path("models/champion/best.pt")
    return str(champ) if t["init"] == "champion" and champ.exists() else str(t["model"])


def clean_metric_name(k: str) -> str:
    """Sanitize Ultralytics CSV column names for MLflow metric logging."""
    return k.strip().replace("(B)", "").replace("(", "").replace(")", "")


class YoloPyfunc(mlflow.pyfunc.PythonModel):
    """Lets MLflow serve or load the detector through the generic pyfunc API."""

    def load_context(self, context) -> None:
        self.model = YOLO(context.artifacts["weights"])

    def predict(self, context, model_input, params=None):
        res = self.model.predict(list(model_input["image_path"]), verbose=False)
        return [
            {
                "boxes": r.boxes.xyxy.tolist(),
                "cls": r.boxes.cls.tolist(),
                "conf": r.boxes.conf.tolist(),
            }
            for r in res
        ]


def main(params_path: Path = Path("params.yaml")) -> dict:
    """Train YOLO from params.yaml, log everything to MLflow, and save best.pt + metrics."""
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass
    t_start = time.perf_counter()
    p = yaml.safe_load(params_path.read_text())
    t, week = p["train"], p["week"]
    data_yaml = "data/processed/dataset.yaml"
    manifest_path = Path("data/processed/manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    exp_name = os.environ.get("DVC_EXP_NAME", "workspace")

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///reports/mlflow.db")
    mlflow.set_experiment("yolo-detector")
    with mlflow.start_run(run_name=f"{week}/{exp_name}") as run:
        mlflow.set_tags(
            lineage_tags(
                week=week,
                exp_name=exp_name,
                data_version=str(manifest.get("data_version", "unregistered")),
                init_mode=str(t["init"]),
            )
        )
        mlflow.log_params({f"train.{k}": v for k, v in t.items()})
        mlflow.log_params({f"data.{k}": v for k, v in p["data"].items() if not isinstance(v, list)})
        mlflow.log_params(
            {
                f"manifest.{k}": v
                for k, v in manifest.items()
                if isinstance(v, (int, float, str))
            }
        )

        model = YOLO(init_weights(t))
        model.train(
            data=data_yaml,
            epochs=int(t["epochs"]),
            imgsz=int(t["imgsz"]),
            batch=int(t["batch"]),
            lr0=float(t["lr0"]),
            freeze=t["freeze"] or None,
            device=t["device"],
            seed=int(p["data"]["seed"]),
            deterministic=True,
            patience=10,
            project="runs",
            name=run.info.run_id,
            exist_ok=True,
            plots=True,
            verbose=False,
        )
        save_dir = Path(model.trainer.save_dir)

        results_csv = save_dir / "results.csv"
        if results_csv.exists():
            df = pd.read_csv(results_csv)
            df.columns = [c.strip() for c in df.columns]
            for _, row in df.iterrows():
                mlflow.log_metrics(
                    {clean_metric_name(k): float(row[k]) for k in df.columns if k != "epoch"},
                    step=int(row["epoch"]),
                )

        best = save_dir / "weights" / "best.pt"
        if not best.exists():
            best = save_dir / "weights" / "last.pt"

        val = YOLO(str(best)).val(
            data=data_yaml, imgsz=int(t["imgsz"]), device=t["device"], verbose=False
        )
        duration_sec = time.perf_counter() - t_start
        metrics = {
            "val_map50_95": float(val.box.map),
            "val_map50": float(val.box.map50),
            "val_precision": float(val.box.mp),
            "val_recall": float(val.box.mr),
            "duration_sec": float(duration_sec),
        }
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(save_dir), artifact_path="yolo_run")
        pip_freeze = sh([sys.executable, "-m", "pip", "freeze"], default="")
        if pip_freeze:
            mlflow.log_text(pip_freeze, "env/requirements.txt")
        mlflow.pyfunc.log_model(
            name="model",
            python_model=YoloPyfunc(),
            artifacts={"weights": str(best)},
            pip_requirements=["ultralytics", "pandas"],
        )

        Path("models/yolo-detector").mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, "models/yolo-detector/best.pt")
        Path("reports").mkdir(exist_ok=True)
        out_metrics = metrics | {"mlflow_run_id": run.info.run_id, "dvc_exp_name": exp_name}
        Path("reports/train_metrics.json").write_text(json.dumps(out_metrics, indent=2))
        return out_metrics


if __name__ == "__main__":
    main()
