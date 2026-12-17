"""T-7.2: Build golden YAML plus night and small-objects (<32x32 px) evaluation slices."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import yaml
from PIL import Image

from clmlops.data.simulate_weeks import night


def _write_yaml(root: Path, names: list[str], out_yaml: Path) -> None:
    out_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(root.resolve()),
                "train": "images",
                "val": "images",
                "names": dict(enumerate(names)),
            },
            sort_keys=False,
        )
    )


def create_slices(
    golden_dir: Path = Path("data/golden"),
    slices_dir: Path = Path("data/slices"),
    params_path: Path = Path("params.yaml"),
    small_px: int = 32,
) -> None:
    """Generate golden/dataset.yaml, slices/night.yaml, and slices/small_objects.yaml."""
    params = yaml.safe_load(params_path.read_text()) if params_path.exists() else {}
    d = params.get("data", {})
    names = d.get("class_names") or [f"class_{i}" for i in range(int(d.get("n_classes", 80)))]

    _write_yaml(golden_dir, names, golden_dir / "dataset.yaml")

    night_dir = slices_dir / "night"
    small_dir = slices_dir / "small_objects"
    for target in (night_dir, small_dir):
        (target / "images").mkdir(parents=True, exist_ok=True)
        (target / "labels").mkdir(parents=True, exist_ok=True)

    imgs = sorted((golden_dir / "images").glob("*")) if (golden_dir / "images").exists() else []
    for p in imgs:
        lbl = golden_dir / "labels" / f"{p.stem}.txt"
        img_cv = cv2.imread(str(p))
        if img_cv is not None:
            cv2.imwrite(str(night_dir / "images" / p.name), night(img_cv, strength=1.0))
            if lbl.exists():
                shutil.copy2(lbl, night_dir / "labels" / lbl.name)

        if lbl.exists():
            with Image.open(p) as im:
                w_px, h_px = im.size
            has_small = False
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    bw, bh = float(parts[3]) * w_px, float(parts[4]) * h_px
                    if bw * bh < (small_px * small_px):
                        has_small = True
                        break
            if has_small:
                shutil.copy2(p, small_dir / "images" / p.name)
                shutil.copy2(lbl, small_dir / "labels" / lbl.name)

    _write_yaml(night_dir, names, slices_dir / "night.yaml")
    _write_yaml(small_dir, names, slices_dir / "small_objects.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create golden, night, and small-object slice YAMLs.")
    parser.add_argument("--golden", type=Path, default=Path("data/golden"))
    parser.add_argument("--slices", type=Path, default=Path("data/slices"))
    args = parser.parse_args()
    create_slices(golden_dir=args.golden, slices_dir=args.slices)
    print("Created golden dataset.yaml, night.yaml, and small_objects.yaml")
