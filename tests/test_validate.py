"""T-3.3: Unit tests for data validation gate."""

from __future__ import annotations

from pathlib import Path

from clmlops.data.validate import md5, validate_week
from tests.conftest import make_image, make_label


def test_validate_passes_clean_week(sample_week: Path) -> None:
    report = validate_week(sample_week, n_classes=5, golden_hashes=set(), min_images=5)
    assert report["passed"] is True
    assert report["errors"] == []


def test_validate_catches_corrupt_image(sample_week: Path) -> None:
    corrupt = sample_week / "images" / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg")
    report = validate_week(sample_week, n_classes=5, golden_hashes=set(), min_images=5)
    assert report["passed"] is False
    assert any("corrupt image corrupt.jpg" in e for e in report["errors"])


def test_validate_catches_bad_label(sample_week: Path) -> None:
    make_label(sample_week / "labels" / "img_00.txt", ["99 0.5 0.5 0.2 0.2", "0 1.5 0.5 0.2 0.2"])
    report = validate_week(sample_week, n_classes=5, golden_hashes=set(), min_images=5)
    assert report["passed"] is False
    assert any("bad class id 99" in e for e in report["errors"])
    assert any("box out of range" in e for e in report["errors"])


def test_validate_catches_golden_leakage(sample_week: Path) -> None:
    leaked = sample_week / "images" / "img_01.jpg"
    golden_hashes = {md5(leaked)}
    report = validate_week(sample_week, n_classes=5, golden_hashes=golden_hashes, min_images=5)
    assert report["passed"] is False
    assert any("LEAKAGE: img_01.jpg" in e for e in report["errors"])


def test_validate_catches_size_outlier_and_class_jump(tmp_path: Path) -> None:
    w_prev = tmp_path / "weeks" / "2026-W46"
    w_cur = tmp_path / "weeks" / "2026-W47"
    for i in range(25):
        make_image(w_prev / "images" / f"p_{i:02d}.jpg", size=(64, 64), color=(i, 10, 20))
        # class 0: 20 instances, class 1: 5 instances (share 0.20)
        cls_id = 1 if i < 5 else 0
        make_label(w_prev / "labels" / f"p_{i:02d}.txt", [f"{cls_id} 0.5 0.5 0.2 0.2"])

    for i in range(25):
        size = (512, 512) if i == 0 else (64, 64)
        make_image(w_cur / "images" / f"c_{i:02d}.jpg", size=size, color=(i, 20, 30))
        # class 0 jumps from ~0.80 -> no, make class 2 jump: add 25 instances of class 1 vs 1 of class 0
        lines = ["1 0.5 0.5 0.2 0.2"] * 10
        make_label(w_cur / "labels" / f"c_{i:02d}.txt", lines)

    # Also test >10x jump explicitly: prev has class 1 share 5/100 = 0.05, cur has 100/100 = 1.0 (20x)
    for i in range(25):
        make_label(w_prev / "labels" / f"p_{i:02d}.txt", ["0 0.5 0.5 0.2 0.2"] * 4 + (["1 0.5 0.5 0.2 0.2"] if i < 5 else []))

    report = validate_week(w_cur, n_classes=5, golden_hashes=set(), min_images=5, prev_week_dir=w_prev)
    assert report["passed"] is False
    assert any("image-size outlier" in e for e in report["errors"])
    assert any("class-mix jump" in e for e in report["errors"])
