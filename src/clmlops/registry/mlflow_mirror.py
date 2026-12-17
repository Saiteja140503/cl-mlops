"""Read-only mirror from GTO model stage tags to MLflow Model Registry aliases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient


def mirror(run_id: str, gto_version: str, stage: str, name: str = "yolo-detector") -> None:
    """Register the MLflow run model and set @champion or @challenger alias."""
    client = MlflowClient()
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_model_version_tag(name, mv.version, "gto_version", gto_version)
    alias = {"prod": "champion", "staging": "challenger"}.get(stage, stage)
    client.set_registered_model_alias(name, alias, mv.version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mirror GTO deployment stage to MLflow alias.")
    parser.add_argument("--version", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--name", default="yolo-detector")
    args = parser.parse_args()

    rid = args.run_id
    if not rid and Path("reports/train_metrics.json").exists():
        rid = json.loads(Path("reports/train_metrics.json").read_text()).get("mlflow_run_id")
    if not rid:
        raise SystemExit("mlflow_run_id not supplied and reports/train_metrics.json missing")
    mirror(run_id=rid, gto_version=args.version, stage=args.stage, name=args.name)
    print(f"Mirrored {args.name} {args.version} ({args.stage}) -> MLflow run {rid}")
