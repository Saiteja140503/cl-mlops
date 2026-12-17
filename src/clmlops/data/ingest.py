"""Ingest a weekly data drop from S3/MinIO or a local drop directory."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def write_manifest(week_dir: Path, injected_drift: str = "none") -> dict:
    """Create or refresh manifest.json for a weekly drop directory."""
    imgs = [p for p in sorted((week_dir / "images").glob("*")) if p.suffix.lower() in IMAGE_EXTS]
    n_labelled = sum((week_dir / "labels" / f"{p.stem}.txt").exists() for p in imgs)
    manifest_path = week_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {
        "week": week_dir.name,
        "n_images": len(imgs),
        "n_labelled": n_labelled,
        "injected_drift": existing.get("injected_drift", injected_drift),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def ingest_week(
    week: str,
    out_root: Path = Path("data/raw/weeks"),
    source_dir: Path | None = None,
    s3_bucket: str | None = None,
    endpoint_url: str | None = None,
    run_dvc_add: bool = False,
) -> Path:
    """Fetch a weekly drop from local source or S3/MinIO, ensure manifest, optionally dvc add."""
    dest = out_root / week
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)

    if source_dir is not None:
        if not source_dir.exists():
            raise FileNotFoundError(f"Source drop directory not found: {source_dir}")
        for sub in ("images", "labels"):
            src_sub = source_dir / sub
            if src_sub.exists():
                for f in src_sub.iterdir():
                    if f.is_file():
                        shutil.copy2(f, dest / sub / f.name)
        src_manifest = source_dir / "manifest.json"
        if src_manifest.exists():
            shutil.copy2(src_manifest, dest / "manifest.json")
    elif s3_bucket:
        ep = endpoint_url or os.environ.get("S3_ENDPOINT", "http://localhost:9000")
        subprocess.run(
            ["aws", "s3", "sync", f"s3://{s3_bucket}/{week}", str(dest), "--endpoint-url", ep],
            check=True,
        )

    imgs = [p for p in (dest / "images").glob("*") if p.suffix.lower() in IMAGE_EXTS]
    if not imgs:
        raise FileNotFoundError(f"No images found for week {week} in {dest}")

    write_manifest(dest)
    if run_dvc_add:
        subprocess.run(["dvc", "add", str(dest)], check=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a weekly data drop.")
    parser.add_argument("--week", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/raw/weeks"))
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--s3-bucket", default=None)
    parser.add_argument("--dvc-add", action="store_true")
    args = parser.parse_args()
    path = ingest_week(
        week=args.week,
        out_root=args.out,
        source_dir=args.source,
        s3_bucket=args.s3_bucket,
        run_dvc_add=args.dvc_add,
    )
    print(f"Ingested {args.week} -> {path}")
