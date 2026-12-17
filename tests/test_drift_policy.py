"""T-4.6, T-5.2, T-5.3: Unit tests for drift policy table, text drift, and LLM judge."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from clmlops.drift.judge import judge_agreement, judge_batch, pairwise_judge
from clmlops.drift.policy import decide
from clmlops.drift.text_drift import text_drift


def _cfg() -> dict:
    return yaml.safe_load(Path("configs/drift.yaml").read_text())


def _signals(mmd_p: float = 0.5, auc: float = 0.5, prop_drift: bool = False, conf_p: float = 0.5) -> dict:
    return {
        "embeddings": {"mmd_p": mmd_p, "auc": auc},
        "properties": {"brightness": {"psi": 0.41 if prop_drift else 0.02, "drift": prop_drift}},
        "predictions": {"conf_ks_p": conf_p, "classes_js": 0.01},
    }


def test_policy_row_none_skip() -> None:
    d = decide(_signals(), _cfg(), n_labelled=200, weeks_since_retrain=1)
    assert d.severity == "none"
    assert d.action == "skip"


def test_policy_row_moderate_retrain() -> None:
    d = decide(_signals(mmd_p=0.001, auc=0.70), _cfg(), n_labelled=150, weeks_since_retrain=1)
    assert d.severity == "moderate"
    assert d.action == "retrain"


def test_policy_row_too_few_labels_request_labels() -> None:
    d = decide(_signals(mmd_p=0.001, auc=0.70), _cfg(), n_labelled=20, weeks_since_retrain=1)
    assert d.action == "request_labels"


def test_policy_row_severe_escalate() -> None:
    d = decide(
        _signals(mmd_p=0.001, auc=0.92, prop_drift=True, conf_p=0.001),
        _cfg(),
        n_labelled=200,
        weeks_since_retrain=1,
    )
    assert d.severity == "severe"
    assert d.action == "escalate"


def test_policy_scheduled_retrain_when_no_drift() -> None:
    d = decide(_signals(), _cfg(), n_labelled=200, weeks_since_retrain=6)
    assert d.severity == "none"
    assert d.action == "retrain"


def test_text_drift_detects_novel_topic() -> None:
    ref = [f"How do I reset password #{i}?" for i in range(40)]
    cur = [f"Forklift aisle safety protocol #{i}" for i in range(40)]

    def fake_encode(texts: list[str]) -> np.ndarray:
        rng = np.random.default_rng(0)
        out = []
        for t in texts:
            base = np.array([1.0, 0.0, 0.0, 0.0]) if "password" in t else np.array([0.0, 1.0, 0.0, 0.0])
            out.append(base + rng.normal(0, 0.02, size=4))
        return np.vstack(out)

    rep = text_drift(ref, cur, encode_fn=fake_encode, k_topics=2)
    assert rep["embeddings"]["auc"] > 0.9
    assert rep["topics"]["novelty_rate"] > 0.5
    assert len(rep["topics"]["novel_examples"]) > 0


def test_judge_batch_pairwise_and_agreement() -> None:
    samples = [{"id": "1", "prompt": "What is PPE?", "response": "Personal protective equipment."}]
    res = judge_batch(
        samples,
        call_llm=lambda _p: json.dumps(
            {"correctness": 5, "helpfulness": 5, "policy_compliance": 5, "rationale": "accurate"}
        ),
    )
    assert res[0]["correctness"] == 5

    pw = pairwise_judge(
        [{"prompt": "Q", "challenger": "better", "champion": "worse"}] * 4,
        call_llm=lambda p: json.dumps({"winner": "A" if "Response A: better" in p else "B", "reason": "ok"}),
    )
    assert pw["challenger_win_rate"] == 1.0

    agr = judge_agreement([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert agr["cohen_kappa_quadratic"] == 1.0
    assert agr["spearman_r"] > 0.99
