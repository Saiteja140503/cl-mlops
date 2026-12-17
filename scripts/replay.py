"""T-9.3: Replay a week's images against the serving /predict endpoint at a configurable rate."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import requests


def replay_week(week_dir: Path, url: str = "http://localhost:8000/predict", rps: float = 5.0) -> None:
    """POST each image in week_dir/images to the serving API."""
    imgs = sorted((week_dir / "images").glob("*"))
    if not imgs:
        raise FileNotFoundError(f"No images found under {week_dir / 'images'}")
    delay = 1.0 / max(0.1, rps)
    for idx, img_path in enumerate(imgs, 1):
        with img_path.open("rb") as fh:
            resp = requests.post(url, files={"file": (img_path.name, fh, "image/jpeg")}, timeout=15)
        resp.raise_for_status()
        if idx % 20 == 0 or idx == len(imgs):
            print(f"[{idx}/{len(imgs)}] status={resp.status_code} version={resp.json().get('model_version')}")
        time.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay weekly traffic to detector API.")
    parser.add_argument("--week-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:8000/predict")
    parser.add_argument("--rps", type=float, default=5.0)
    args = parser.parse_args()
    replay_week(args.week_dir, url=args.url, rps=args.rps)
