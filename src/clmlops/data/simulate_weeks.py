"""Split a YOLO dataset into weekly drops and inject controlled drift."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


def night(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Lower brightness and add sensor noise."""
    alpha = max(0.2, 1.0 - 0.55 * strength)
    beta = -20.0 * strength
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    noise = np.random.normal(0, 8.0 * strength, img.shape).astype(np.int16)
    return np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def fog(img: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Blend uniform light haze over the image."""
    haze = np.full_like(img, 220)
    return cv2.addWeighted(img, 1.0 - strength, haze, strength, 0)


def blur(img: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Apply Gaussian lens blur."""
    k = max(3, int(round(9 * strength)) | 1)
    return cv2.GaussianBlur(img, (k, k), 0)


DRIFTS = {"none": None, "night": night, "fog": fog, "blur": blur}


def carve_golden_set(
    src: Path,
    golden_out: Path,
    golden_fraction: float = 0.15,
    seed: int = 42,
) -> set[str]:
    """Carve out a frozen golden benchmark from src and return golden image filenames."""
    rng = random.Random(seed)
    images = sorted((src / "images").glob("*"))
    rng.shuffle(images)
    n_golden = max(1, int(len(images) * golden_fraction))
    golden_imgs = images[:n_golden]

    (golden_out / "images").mkdir(parents=True, exist_ok=True)
    (golden_out / "labels").mkdir(parents=True, exist_ok=True)
    for p in golden_imgs:
        shutil.copy2(p, golden_out / "images" / p.name)
        lbl = src / "labels" / f"{p.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, golden_out / "labels" / lbl.name)
    return {p.name for p in golden_imgs}


def main(
    src: Path,
    out: Path,
    weeks: int,
    start_week: int,
    drift_from: int,
    drift: str,
    per_week: int,
    seed: int,
    strength: float = 1.0,
    golden_out: Path | None = None,
    golden_fraction: float = 0.15,
) -> None:
    """Slice a YOLO dataset into weekly drops and inject controlled drift."""
    rng = random.Random(seed)
    images = sorted(
        p for p in (src / "images").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if golden_out is not None and not (golden_out / "images").exists():
        excluded = carve_golden_set(src, golden_out, golden_fraction=golden_fraction, seed=seed)
        images = [p for p in images if p.name not in excluded]
    elif golden_out is not None and (golden_out / "images").exists():
        excluded = {p.name for p in (golden_out / "images").glob("*")}
        images = [p for p in images if p.name not in excluded]

    rng.shuffle(images)
    for w in range(weeks):
        tag = f"2026-W{start_week + w:02d}"
        wdir = out / tag
        (wdir / "images").mkdir(parents=True, exist_ok=True)
        (wdir / "labels").mkdir(parents=True, exist_ok=True)
        batch = images[w * per_week : (w + 1) * per_week]
        if len(batch) < per_week and images:
            # Deterministically sample unique images from base pool when base < weeks * per_week
            week_rng = random.Random(f"{seed}:{tag}")
            batch = week_rng.sample(images, min(per_week, len(images)))
        fn = DRIFTS[drift] if w >= drift_from else None
        for p in batch:
            img = cv2.imread(str(p))
            if img is None:
                continue
            if fn is not None:
                img = fn(img, strength=strength)
            cv2.imwrite(str(wdir / "images" / p.name), img)
            lbl = src / "labels" / f"{p.stem}.txt"
            if lbl.exists():
                shutil.copy2(lbl, wdir / "labels" / lbl.name)
        manifest = {
            "week": tag,
            "n_images": len(batch),
            "injected_drift": drift if fn else "none",
            "drift_strength": strength if fn else 0.0,
            "n_labelled": sum((wdir / "labels" / f"{p.stem}.txt").exists() for p in batch),
        }
        (wdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(tag, manifest)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Simulate weekly YOLO data drops.")
    a.add_argument("--src", type=Path, required=True)
    a.add_argument("--out", type=Path, default=Path("data/raw/weeks"))
    a.add_argument("--weeks", type=int, default=6)
    a.add_argument("--start-week", type=int, default=46)
    a.add_argument("--drift-from", type=int, default=3)
    a.add_argument("--drift", choices=list(DRIFTS), default="night")
    a.add_argument("--strength", type=float, default=1.0)
    a.add_argument("--per-week", type=int, default=200)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--golden-out", type=Path, default=Path("data/golden"))
    a.add_argument("--golden-fraction", type=float, default=0.15)
    args = a.parse_args()
    main(**vars(args))
