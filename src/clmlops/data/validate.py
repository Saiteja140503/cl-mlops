"""Hard data validation gate before drift detection or training."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def md5(p: Path) -> str:
    """Compute MD5 hex digest of a file."""
    return hashlib.md5(p.read_bytes()).hexdigest()


def _class_counts(week_dir: Path) -> Counter[int]:
    """Count label instances per class ID in a week directory."""
    counts: Counter[int] = Counter()
    lbl_dir = week_dir / "labels"
    if not lbl_dir.exists():
        return counts
    for lbl in sorted(lbl_dir.glob("*.txt")):
        for line in lbl.read_text().splitlines():
            parts = line.split()
            if parts and parts[0].isdigit():
                counts[int(parts[0])] += 1
    return counts


def _previous_week_dir(week_dir: Path) -> Path | None:
    """Return the immediately preceding week folder if present."""
    parent = week_dir.parent
    if not parent.exists():
        return None
    candidates = sorted(
        d for d in parent.iterdir() if d.is_dir() and d.name < week_dir.name and (d / "labels").exists()
    )
    return candidates[-1] if candidates else None


def validate_week(
    week_dir: Path,
    n_classes: int,
    golden_hashes: set[str],
    min_images: int = 50,
    prev_week_dir: Path | None = None,
    max_class_jump: float = 10.0,
) -> dict:
    """Validate images, labels, leakage, image-size outliers, and class-mix jumps."""
    errors: list[str] = []
    warnings: list[str] = []
    hashes: dict[str, str] = {}
    widths: list[int] = []
    heights: list[int] = []
    img_sizes: list[tuple[str, int, int]] = []

    img_dir = week_dir / "images"
    imgs = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS) if img_dir.exists() else []
    if len(imgs) < min_images:
        errors.append(f"only {len(imgs)} images (< {min_images})")

    for img in imgs:
        try:
            with Image.open(img) as im:
                im.verify()
            with Image.open(img) as im:
                w, h_px = im.size
        except Exception as exc:
            errors.append(f"corrupt image {img.name}: {exc}")
            continue

        if w < 32 or h_px < 32:
            errors.append(f"image-size outlier {img.name}: {w}x{h_px} (< 32px)")
        widths.append(w)
        heights.append(h_px)
        img_sizes.append((img.name, w, h_px))

        h = md5(img)
        if h in golden_hashes:
            errors.append(f"LEAKAGE: {img.name} is in the golden set")
        if h in hashes:
            warnings.append(f"duplicate {img.name} == {hashes[h]}")
        hashes[h] = img.name

        lbl = week_dir / "labels" / f"{img.stem}.txt"
        if not lbl.exists():
            warnings.append(f"no label for {img.name} (treated as unlabelled)")
            continue
        for ln, line in enumerate(lbl.read_text().splitlines(), 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                errors.append(f"{lbl.name}:{ln} expected 5 fields")
                continue
            c, *box = parts
            if not c.isdigit() or int(c) >= n_classes:
                errors.append(f"{lbl.name}:{ln} bad class id {c}")
                continue
            try:
                x, y, bw, bh = map(float, box)
            except ValueError:
                errors.append(f"{lbl.name}:{ln} non-numeric box {box}")
                continue
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                errors.append(f"{lbl.name}:{ln} box out of range {box}")

    # T-3.2 Check 1: image-size outlier detection against week median
    if len(widths) >= 5:
        med_w = float(np.median(widths))
        med_h = float(np.median(heights))
        for name, w, h_px in img_sizes:
            ratio_w = max(w / max(med_w, 1.0), med_w / max(w, 1.0))
            ratio_h = max(h_px / max(med_h, 1.0), med_h / max(h_px, 1.0))
            if ratio_w > 4.0 or ratio_h > 4.0:
                errors.append(
                    f"image-size outlier {name}: {w}x{h_px} deviates >4x from median {med_w:.0f}x{med_h:.0f}"
                )

    # T-3.2 Check 2: class-mix sanity check (>10x jump week-on-week)
    prev = prev_week_dir if prev_week_dir is not None else _previous_week_dir(week_dir)
    if prev is not None and prev.exists():
        cur_counts = _class_counts(week_dir)
        prev_counts = _class_counts(prev)
        cur_total = sum(cur_counts.values())
        prev_total = sum(prev_counts.values())
        if cur_total > 0 and prev_total > 0:
            for cls_id in set(cur_counts) | set(prev_counts):
                prev_share = prev_counts.get(cls_id, 0) / prev_total
                cur_share = cur_counts.get(cls_id, 0) / cur_total
                if prev_counts.get(cls_id, 0) >= 5 and prev_share > 0:
                    jump = cur_share / prev_share
                    if jump > max_class_jump:
                        errors.append(
                            f"class-mix jump for class {cls_id}: {prev_share:.3f} -> {cur_share:.3f} ({jump:.1f}x > {max_class_jump}x)"
                        )

    return {
        "week": week_dir.name,
        "n_images": len(imgs),
        "passed": not errors,
        "errors": errors[:200],
        "warnings": warnings[:200],
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python -m clmlops.data.validate <week_dir> <n_classes>")
    week_dir = Path(sys.argv[1])
    n_classes = int(sys.argv[2])
    golden_dir = Path("data/golden/images")
    golden = {md5(p) for p in golden_dir.glob("*") if p.is_file()} if golden_dir.exists() else set()
    report = validate_week(week_dir, n_classes, golden)
    Path("reports").mkdir(exist_ok=True)
    Path(f"reports/validation_{week_dir.name}.json").write_text(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
