"""T-11.3: Integration test for weekly orchestrator (idempotency, dry-run, 3-week flow)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from clmlops.pipeline import weekly
from tests.conftest import make_image, make_label


def test_weekly_orchestrator_3_weeks_idempotent_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "params.yaml").write_text(
        yaml.safe_dump(
            {
                "week": "2026-W46",
                "data": {"seed": 42, "n_classes": 2, "replay_ratio": 0.3, "val_fraction": 0.2},
                "train": {"imgsz": 160, "device": "cpu"},
                "budget": {"max_compute_hours_per_week": 4.0},
            }
        )
    )
    (tmp_path / "configs" / "drift.yaml").write_text(
        yaml.safe_dump(
            {
                "reference_window_weeks": 2,
                "layers": {
                    "properties": {"alpha": 0.05, "psi_moderate": 0.1, "psi_severe": 0.25},
                    "embeddings": {"mmd_alpha": 0.01, "auc_moderate": 0.65, "auc_severe": 0.80},
                    "predictions": {"ks_alpha": 0.01, "js_moderate": 0.05, "js_severe": 0.15},
                },
                "policy": {"max_weeks_without_retrain": 6, "min_new_labelled_images": 10},
            }
        )
    )
    (tmp_path / "configs" / "promotion.yaml").write_text(
        yaml.safe_dump(
            {
                "primary_metric": "map50_95",
                "gates": {
                    "new_week_min_gain": 0.01,
                    "golden_max_drop": 0.01,
                    "slices": {},
                    "max_latency_p95_ms": 150,
                    "max_latency_regression_pct": 15,
                    "max_size_mb": 20,
                },
            }
        )
    )

    for wk in ("2026-W46", "2026-W47", "2026-W48"):
        wdir = tmp_path / "data" / "raw" / "weeks" / wk
        for i in range(30):
            make_image(wdir / "images" / f"img_{i}.jpg", size=(160, 160), color=(i * 4, 50, 50))
            make_label(wdir / "labels" / f"img_{i}.txt", ["0 0.5 0.5 0.2 0.2"])
        (wdir / "manifest.json").write_text(json.dumps({"week": wk, "n_images": 30, "n_labelled": 30}))

    (tmp_path / "models" / "yolo-detector").mkdir(parents=True)
    (tmp_path / "models" / "yolo-detector" / "best.pt").write_bytes(b"weights")
    (tmp_path / "models" / "champion").mkdir(parents=True)
    (tmp_path / "models" / "champion" / "best.pt").write_bytes(b"weights")

    # Stub subprocesses and heavy ML calls so the orchestrator control flow runs fast in CI
    def fake_sh(*cmd: str) -> None:
        if len(cmd) >= 3 and cmd[:2] == ("dvc", "repro") and "drift" in cmd:
            wk = yaml.safe_load((tmp_path / "params.yaml").read_text())["week"]
            drifted = wk == "2026-W48"
            (tmp_path / "reports" / f"drift_{wk}.json").write_text(
                json.dumps(
                    {
                        "embeddings": {"mmd_p": 0.001 if drifted else 0.5, "auc": 0.72 if drifted else 0.51},
                        "properties": {},
                        "predictions": {"conf_ks_p": 0.5, "classes_js": 0.0},
                    }
                )
            )

    monkeypatch.setattr(weekly, "sh", fake_sh)
    monkeypatch.setattr(weekly, "wait_for_queue", lambda timeout_h=5.0: None)
    monkeypatch.setattr(weekly, "total_compute_hours", lambda _w: 0.1)
    monkeypatch.setattr(
        weekly,
        "best_experiment",
        lambda w: {"run_id": f"run_{w}", "dvc_exp": "exp_1", "val_map50_95": 0.75},
    )
    monkeypatch.setattr(
        weekly,
        "champion_vs_challenger",
        lambda *_a, **_kw: {
            "sets": {
                "golden": {"champion": {"map50_95": 0.70}, "challenger": {"map50_95": 0.71}},
                "new_week": {"champion": {"map50_95": 0.50}, "challenger": {"map50_95": 0.62}},
            },
            "latency": {"champion": {"p95": 30.0}, "challenger": {"p95": 31.0}},
            "size_mb": {"champion": 6.0, "challenger": 6.0},
        },
    )
    monkeypatch.setattr(weekly, "register_and_stage", lambda *_a, **_kw: "v1.1.0")
    (tmp_path / "reports" / "state.json").write_text(
        json.dumps({"last_retrain_week": "2026-W46", "done": []})
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")

    r1 = weekly.run("2026-W46")
    r2 = weekly.run("2026-W47")
    r3_dry = weekly.run("2026-W48", dry_run=True)
    r3 = weekly.run("2026-W48", dry_run=False)
    r3_repeat = weekly.run("2026-W48")

    assert r1["action"] == "skip"
    assert r2["action"] == "skip"
    assert r3_dry["action"] == "retrain"
    assert r3["action"] == "retrain"
    assert r3_repeat["action"] == "already_done"
