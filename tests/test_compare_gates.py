"""T-7.3 & T-7.6: Unit tests for promotion gates, bootstrap CI, and golden regression."""

from __future__ import annotations

from pathlib import Path

import yaml

from clmlops.evaluate.compare import apply_gates, bootstrap_gain_ci


def _promo_cfg() -> dict:
    return yaml.safe_load(Path("configs/promotion.yaml").read_text())


def _base_report(
    new_champ: float = 0.50,
    new_chall: float = 0.55,
    golden_champ: float = 0.65,
    golden_chall: float = 0.65,
    champ_scores: list[float] | None = None,
    chall_scores: list[float] | None = None,
) -> dict:
    return {
        "sets": {
            "golden": {
                "champion": {"map50_95": golden_champ, "per_class_map50_95": {"person": 0.60}},
                "challenger": {"map50_95": golden_chall, "per_class_map50_95": {"person": 0.60}},
            },
            "new_week": {
                "champion": {"map50_95": new_champ, "per_image_scores": champ_scores or [0.5] * 40},
                "challenger": {"map50_95": new_chall, "per_image_scores": chall_scores or [0.6] * 40},
            },
            "night": {
                "champion": {"map50_95": 0.30},
                "challenger": {"map50_95": 0.45},
            },
            "small_objects": {
                "champion": {"map50_95": 0.22},
                "challenger": {"map50_95": 0.28},
            },
        },
        "latency": {"champion": {"p95": 40.0}, "challenger": {"p95": 42.0}},
        "size_mb": {"champion": 6.0, "challenger": 6.1},
    }


def test_apply_gates_promotes_valid_challenger() -> None:
    res = apply_gates(_base_report(), _promo_cfg())
    assert res["promote"] is True


def test_apply_gates_rejects_golden_regression_by_3_points() -> None:
    """T-7.6: Higher new-week mAP but regresses on golden by 3 points -> must reject."""
    rep = _base_report(new_champ=0.50, new_chall=0.60, golden_champ=0.65, golden_chall=0.62)
    res = apply_gates(rep, _promo_cfg())
    assert res["promote"] is False
    failed = {c["gate"] for c in res["checks"] if not c["pass"]}
    assert "golden_regression" in failed


def test_bootstrap_gain_ci_rejects_noisy_gain() -> None:
    # Half images +0.10, half -0.09 -> mean positive (+0.005) but 5th pct CI crosses 0
    c_scores = [0.5] * 40
    x_scores = [0.6 if i % 2 == 0 else 0.41 for i in range(40)]
    ci = bootstrap_gain_ci(c_scores, x_scores, n_resamples=1000)
    assert ci["pass"] is False
