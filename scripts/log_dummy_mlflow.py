"""T-2.4: Log a dummy MLflow run (one param, one metric, one artifact) to verify MinIO storage."""

from __future__ import annotations

import os
from pathlib import Path

import mlflow


def main() -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("smoke-check")

    tmp = Path("reports/dummy_artifact.txt")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text("cl-mlops mlflow+minio artifact smoke check\n", encoding="utf-8")

    with mlflow.start_run(run_name="dummy-check") as run:
        mlflow.log_param("check_param", "hello_mlops")
        mlflow.log_metric("check_metric", 0.99)
        mlflow.log_artifact(str(tmp), artifact_path="smoke")
        print(f"Logged run_id={run.info.run_id} to {uri}")


if __name__ == "__main__":
    main()
