"""Track B: LLM-as-judge scoring, pairwise evaluation, and human-agreement metrics."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable

from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

JUDGE_PROMPT = """You are grading an assistant's answer.
Question: {q}
Answer: {a}
Score 1-5 for each: correctness, helpfulness, policy_compliance.
Return JSON: {{"correctness": int, "helpfulness": int, "policy_compliance": int, "rationale": str}}"""

PAIRWISE_PROMPT = """Compare two answers to the same question. Ignore answer length; judge accuracy and helpfulness.
Question: {q}
Response A: {a}
Response B: {b}
Return JSON: {{"winner": "A" | "B" | "tie", "reason": str}}"""


def parse_json_safely(raw: str) -> dict:
    """Extract the first JSON object from an LLM response string."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {"correctness": 0, "helpfulness": 0, "policy_compliance": 0, "parse_error": True, "raw": raw}


def judge_batch(samples: list[dict], call_llm: Callable[[str], str]) -> list[dict]:
    """Score a batch of {id, prompt, response} dicts using an injected call_llm function."""
    out = []
    for s in samples:
        raw = call_llm(JUDGE_PROMPT.format(q=s["prompt"], a=s["response"]))
        out.append(parse_json_safely(raw) | {"id": s["id"]})
    return out


def pairwise_judge(
    pairs: list[dict],
    call_llm: Callable[[str], str],
    seed: int = 42,
) -> dict:
    """Compare challenger vs champion with randomized A/B position to prevent position bias."""
    rng = random.Random(seed)
    wins = 0
    losses = 0
    ties = 0
    details = []
    for item in pairs:
        swap = rng.random() < 0.5
        a_resp = item["challenger"] if not swap else item["champion"]
        b_resp = item["champion"] if not swap else item["challenger"]
        raw = call_llm(PAIRWISE_PROMPT.format(q=item["prompt"], a=a_resp, b=b_resp))
        parsed = parse_json_safely(raw)
        w = parsed.get("winner", "tie")
        if w == "tie":
            ties += 1
            winner_model = "tie"
        elif (w == "A" and not swap) or (w == "B" and swap):
            wins += 1
            winner_model = "challenger"
        else:
            losses += 1
            winner_model = "champion"
        details.append({"prompt": item["prompt"], "winner": winner_model, "swapped": swap})

    total = max(1, wins + losses + ties)
    return {
        "challenger_win_rate": (wins + 0.5 * ties) / total,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "details": details,
    }


def judge_agreement(human_scores: list[int], judge_scores: list[int]) -> dict:
    """Compute Cohen's kappa and Spearman rank correlation against a human calibration set."""
    kappa = float(cohen_kappa_score(human_scores, judge_scores, weights="quadratic"))
    rho, p_val = spearmanr(human_scores, judge_scores)
    return {
        "cohen_kappa_quadratic": kappa,
        "spearman_r": float(rho),
        "spearman_p": float(p_val),
    }
