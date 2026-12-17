"""T-6.5: CI smoke training test (1 epoch, 32 synthetic images, imgsz=160, CPU)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.conftest import make_image, make_label


@pytest.mark.slow
def test_smoke_train_one_epoch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify YOLO training + MLflow logging executes end-to-end on tiny synthetic data."""
    from clmlops.train import train_yolo

    ds = tmp_path / "data" / "processed"
    for split, count in (("train", 24), ("val", 8)):
        for i in range(count):
            make_image(ds / split / "images" / f"s_{i}.jpg", size=(160, 160), color=(i * 5, 80, 120))
            make_label(ds / split / "labels" / f"s_{i}.txt", ["0 0.5 0.5 0.3 0.3"])

    (ds / "dataset.yaml").write_text(
        yaml.safe_dump(
            {
                "path": str(ds.resolve()),
                "train": "train/images",
                "val": "val/images",
                "names": {0: "object"},
            }
        )
    )
    (ds / "manifest.json").write_text('{"week": "2026-W46", "data_version": "smoke"}')

    params = tmp_path / "params.yaml"
    params.write_text(
        yaml.safe_dump(
            {
                "week": "2026-W46",
                "data": {"seed": 42, "replay_ratio": 0.3, "val_fraction": 0.2},
                "train": {
                    "model": "yolo11n.pt",
                    "init": "pretrained",
                    "epochs": 1,
                    "imgsz": 160,
                    "batch": 8,
                    "lr0": 0.005,
                    "freeze": 0,
                    "device": "cpu",
                },
            }
        )
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    metrics = train_yolo.main(params_path=params)
    assert "val_map50_95" in metrics
    assert (tmp_path / "models" / "yolo-detector" / "best.pt").exists()
