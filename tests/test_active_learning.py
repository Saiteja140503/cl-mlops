"""Unit tests for active learning, preferences schema, and Track B DPO gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from clmlops.feedback.active_learning import select_for_review, uncertainty_score
from clmlops.feedback.dpo_train import apply_llm_gates, length_controlled_win_rate
from clmlops.feedback.preferences import (
    Preference,
    load_preferences_jsonl,
    save_preferences_jsonl,
    to_dpo_rows,
)


def test_uncertainty_and_select_for_review() -> None:
    assert uncertainty_score([]) == 0.5
    assert uncertainty_score([0.4]) > uncertainty_score([0.99])

    records = [{"conf": [0.35], "cls": [0], "shadow": {"cls": [0, 1]}} for _ in range(20)]
    emb = np.eye(20)
    novelty = np.linspace(0.0, 1.0, 20)
    chosen = select_for_review(records, emb, novelty, budget=5)
    assert len(chosen) == 5
    assert len(set(chosen)) == 5


def test_preferences_and_llm_gates(tmp_path: Path) -> None:
    prefs = [
        Preference(
            id="p1",
            prompt="What is PPE?",
            chosen="Personal protective equipment worn to reduce workplace hazards.",
            rejected="Stuff.",
            source="ab_test",
            model_versions={"chosen": "v1.1", "rejected": "v1.0"},
        )
    ]
    out = save_preferences_jsonl(prefs, tmp_path / "2026-W50.jsonl")
    loaded = load_preferences_jsonl(out)
    rows = to_dpo_rows(loaded)
    assert rows[0]["prompt"] == "What is PPE?"

    pairs = [{"champion": "short ans", "challenger": "similar len"}] * 10
    details = [{"winner": "challenger"} for _ in range(7)] + [{"winner": "champion"} for _ in range(3)]
    lc_wr = length_controlled_win_rate(details, pairs)
    assert lc_wr >= 0.65

    cfg = yaml.safe_load(Path("configs/promotion.yaml").read_text())
    gates = apply_llm_gates(
        {
            "win_rate": 0.70,
            "length_controlled_win_rate": lc_wr,
            "golden_champ": 0.80,
            "golden_chall": 0.80,
            "safety_champ": 0.95,
            "safety_chall": 0.95,
        },
        cfg,
    )
    assert gates["promote"] is True
