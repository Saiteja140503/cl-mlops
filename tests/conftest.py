"""Shared pytest fixtures for synthetic YOLO images and labels."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image


def make_image(path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (128, 128, 128)) -> Path:
    """Create a valid RGB JPEG image on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="JPEG")
    return path


def make_label(path: Path, lines: list[str]) -> Path:
    """Write a YOLO-format label file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def sample_week(tmp_path: Path) -> Path:
    """Create a valid 10-image week directory."""
    wdir = tmp_path / "weeks" / "2026-W46"
    for i in range(10):
        make_image(wdir / "images" / f"img_{i:02d}.jpg", color=(100 + i, 110, 120))
        make_label(wdir / "labels" / f"img_{i:02d}.txt", ["0 0.5 0.5 0.2 0.2"])
    return wdir
