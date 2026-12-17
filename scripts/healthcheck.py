"""Verify local MLOps platform services and MinIO buckets are reachable (T-2.2)."""

from __future__ import annotations

import argparse
import os
import sys

import boto3
import requests

REQUIRED_BUCKETS = ("dvc-store", "mlflow", "drops")

SERVICES = {
    "minio": "http://127.0.0.1:9000/minio/health/live",
    "mlflow": "http://127.0.0.1:5000/health",
    "pushgateway": "http://127.0.0.1:9091/-/healthy",
    "prometheus": "http://127.0.0.1:9090/-/healthy",
    "grafana": "http://127.0.0.1:3000/api/health",
    "label-studio": "http://127.0.0.1:8080/health",
}


def check_services(skip_optional: bool = False) -> list[str]:
    """Return list of failed health check descriptions."""
    failures: list[str] = []
    for name, url in SERVICES.items():
        if skip_optional and name in ("grafana", "label-studio", "prometheus", "pushgateway"):
            continue
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code >= 400:
                failures.append(f"{name} ({url}) returned HTTP {resp.status_code}")
            else:
                print(f"[ok] {name}: {url}")
        except Exception as exc:
            failures.append(f"{name} ({url}) unreachable: {exc}")

    if not skip_optional:
        endpoint = os.environ.get("S3_ENDPOINT", "http://127.0.0.1:9000")
        key = os.environ.get("AWS_ACCESS_KEY_ID", os.environ.get("MINIO_ROOT_USER", "minioadmin"))
        secret = os.environ.get(
            "AWS_SECRET_ACCESS_KEY", os.environ.get("MINIO_ROOT_PASSWORD", "minioadmin")
        )
        try:
            s3 = boto3.client(
                "s3",
                endpoint_url=endpoint,
                aws_access_key_id=key,
                aws_secret_access_key=secret,
            )
            existing = {b["Name"] for b in s3.list_buckets().get("Buckets", [])}
            for bucket in REQUIRED_BUCKETS:
                if bucket not in existing:
                    failures.append(f"Missing MinIO bucket: {bucket}")
                else:
                    print(f"[ok] bucket: s3://{bucket}")
        except Exception as exc:
            failures.append(f"MinIO S3 check failed: {exc}")

    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify platform health and MinIO buckets.")
    parser.add_argument("--skip-optional", action="store_true")
    args = parser.parse_args()
    errs = check_services(skip_optional=args.skip_optional)
    if errs:
        for e in errs:
            print(f"[FAIL] {e}", file=sys.stderr)
        sys.exit(1)
    print("All platform checks passed.")
