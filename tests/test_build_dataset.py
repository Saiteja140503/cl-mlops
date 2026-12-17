"""T-3.4 & T-10.3: Unit tests for dataset builder, test/ exclusion, replay, and feedback."""

from __future__ import annotations

from pathlib import Path

from clmlops.data.build_dataset import build
from tests.conftest import make_image, make_label


def test_build_excludes_test_slice_and_oversamples_feedback(tmp_path: Path) -> None:
    weeks_dir = tmp_path / "weeks"
    fb_dir = tmp_path / "feedback"
    out_dir = tmp_path / "processed"

    # Prior week W46 (replay pool)
    for i in range(10):
        make_image(weeks_dir / "2026-W46" / "images" / f"old_{i}.jpg", color=(i, 0, 0))
        make_label(weeks_dir / "2026-W46" / "labels" / f"old_{i}.txt", ["0 0.5 0.5 0.2 0.2"])

    # Current week W47 (20 images -> 4 held out to test/, 16 remain for train/val)
    for i in range(20):
        make_image(weeks_dir / "2026-W47" / "images" / f"new_{i}.jpg", color=(0, i, 0))
        make_label(weeks_dir / "2026-W47" / "labels" / f"new_{i}.txt", ["0 0.5 0.5 0.2 0.2"])

    # Feedback (2 unique images, oversampled x3 = 6)
    for i in range(2):
        make_image(fb_dir / "2026-W46" / "images" / f"fb_{i}.jpg", color=(0, 0, i))
        make_label(fb_dir / "2026-W46" / "labels" / f"fb_{i}.txt", ["0 0.5 0.5 0.2 0.2"])

    manifest = build(
        week="2026-W47",
        weeks_dir=weeks_dir,
        feedback_dir=fb_dir,
        out=out_dir,
        replay_ratio=0.3,
        val_fraction=0.2,
        seed=42,
        names=["person"],
        feedback_oversample=3,
        test_fraction=0.2,
    )

    assert (weeks_dir / "2026-W47" / "test.yaml").exists()
    test_imgs = list((weeks_dir / "2026-W47" / "test" / "images").glob("*.jpg"))
    assert len(test_imgs) == 4
    assert manifest["n_new"] == 16
    assert manifest["n_feedback_unique"] == 2
    assert manifest["n_feedback"] == 6
    assert manifest["n_replay"] == 9  # int((16 + 6) * 0.3 / 0.7) = 9
    assert (out_dir / "dataset.yaml").exists()
    assert (out_dir / "manifest.json").exists()
