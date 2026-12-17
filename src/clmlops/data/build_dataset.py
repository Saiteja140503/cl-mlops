"""Build train/val YOLO dataset with replay, feedback oversampling, and held-out week test slice."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def labelled_images(root: Path) -> list[Path]:
    """Return image paths under root/images that have a matching label under root/labels."""
    img_dir = root / "images"
    lbl_dir = root / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        return []
    return [
        p
        for p in sorted(img_dir.glob("*"))
        if p.suffix.lower() in IMAGE_EXTS and (lbl_dir / f"{p.stem}.txt").exists()
    ]


def ensure_week_test_split(
    week_dir: Path,
    names: list[str],
    test_fraction: float = 0.2,
    seed: int = 42,
) -> Path:
    """Hold out 20% of a labelled week into week_dir/test/ with test.yaml (once, idempotently)."""
    test_dir = week_dir / "test"
    test_yaml = week_dir / "test.yaml"
    if test_dir.exists() and test_yaml.exists():
        return test_yaml

    imgs = labelled_images(week_dir)
    rng = random.Random(f"{seed}:{week_dir.name}")
    shuffled = list(imgs)
    rng.shuffle(shuffled)
    n_test = max(1, int(len(shuffled) * test_fraction)) if shuffled else 0
    test_imgs = shuffled[:n_test]

    (test_dir / "images").mkdir(parents=True, exist_ok=True)
    (test_dir / "labels").mkdir(parents=True, exist_ok=True)
    for img in test_imgs:
        shutil.move(str(img), str(test_dir / "images" / img.name))
        lbl = week_dir / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.move(str(lbl), str(test_dir / "labels" / lbl.name))

    test_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(test_dir.resolve()),
                "train": "images",
                "val": "images",
                "names": dict(enumerate(names)),
            },
            sort_keys=False,
        )
    )
    return test_yaml


def copy_split(items: list[Path], dest: Path, prefix_tag: str = "") -> None:
    """Copy image and matching label files into dest/images and dest/labels."""
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    for idx, img in enumerate(items):
        # Support multiple copies (e.g. feedback oversampling) without filename collisions
        stem = f"{prefix_tag}{idx}_{img.stem}" if prefix_tag else f"{img.parent.parent.name}_{idx}_{img.stem}"
        shutil.copy2(img, dest / "images" / f"{stem}{img.suffix}")
        lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, dest / "labels" / f"{stem}.txt")


def _feedback_images(feedback_dir: Path) -> list[Path]:
    """Collect all labelled images directly under feedback_dir or its weekly subdirectories."""
    if not feedback_dir.exists():
        return []
    items = labelled_images(feedback_dir)
    for sub in sorted(feedback_dir.iterdir()):
        if sub.is_dir():
            items.extend(labelled_images(sub))
    return items


def build(
    week: str,
    weeks_dir: Path,
    feedback_dir: Path,
    out: Path,
    replay_ratio: float,
    val_fraction: float,
    seed: int,
    names: list[str],
    feedback_oversample: int = 2,
    test_fraction: float = 0.2,
    data_version: str = "unregistered",
) -> dict:
    """Build train/val splits from new week + oversampled feedback + older replay sample."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)

    # Ensure held-out test slice exists for the current week so build never touches test/
    cur_week_dir = weeks_dir / week
    if cur_week_dir.exists():
        ensure_week_test_split(cur_week_dir, names=names, test_fraction=test_fraction, seed=seed)

    new = labelled_images(cur_week_dir)
    fb_raw = _feedback_images(feedback_dir)
    fb = fb_raw * max(1, feedback_oversample) if fb_raw else []

    older = [
        p
        for w in sorted(weeks_dir.iterdir())
        if w.is_dir() and w.name < week
        for p in labelled_images(w)  # only reads w/images, never w/test
    ]

    base_count = len(new) + len(fb)
    n_replay = int(base_count * replay_ratio / max(1e-6, 1.0 - replay_ratio)) if base_count else 0
    replay = rng.sample(older, min(n_replay, len(older))) if older and n_replay > 0 else []

    pool = new + fb + replay
    if not pool:
        raise RuntimeError(f"Empty training pool for week {week}")

    rng.shuffle(pool)
    n_val = max(1, int(len(pool) * val_fraction)) if len(pool) > 1 else 0
    copy_split(pool[n_val:], out / "train")
    copy_split(pool[:n_val], out / "val")

    (out / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(out.resolve()),
                "train": "train/images",
                "val": "val/images",
                "names": dict(enumerate(names)),
            },
            sort_keys=False,
        )
    )

    manifest = {
        "week": week,
        "data_version": data_version,
        "n_new": len(new),
        "n_feedback_unique": len(fb_raw),
        "n_feedback": len(fb),
        "n_replay": len(replay),
        "n_train": len(pool) - n_val,
        "n_val": n_val,
        "replay_ratio": replay_ratio,
        "feedback_oversample": feedback_oversample,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def _default_class_names(n_classes: int, configured: list[str] | None) -> list[str]:
    if configured:
        return list(configured)
    return [f"class_{i}" for i in range(n_classes)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build processed YOLO training dataset.")
    parser.add_argument("--week", required=True)
    parser.add_argument("--weeks-dir", type=Path, default=Path("data/raw/weeks"))
    parser.add_argument("--feedback-dir", type=Path, default=Path("data/feedback"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()

    params = yaml.safe_load(args.params.read_text()) if args.params.exists() else {}
    d = params.get("data", {})
    names = _default_class_names(int(d.get("n_classes", 80)), d.get("class_names"))
    manifest = build(
        week=args.week,
        weeks_dir=args.weeks_dir,
        feedback_dir=args.feedback_dir,
        out=args.out,
        replay_ratio=float(d.get("replay_ratio", 0.3)),
        val_fraction=float(d.get("val_fraction", 0.15)),
        seed=int(d.get("seed", 42)),
        names=names,
        feedback_oversample=int(d.get("feedback_oversample", 2)),
    )
    print(json.dumps(manifest, indent=2))
