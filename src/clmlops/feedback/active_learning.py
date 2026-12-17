"""Active learning selection combining uncertainty, novelty, disagreement, and k-center diversity."""

from __future__ import annotations

import numpy as np


def uncertainty_score(confs: list[float]) -> float:
    """Score prediction uncertainty from box confidences (higher = more informative)."""
    if not confs:
        return 0.5
    c = np.asarray(confs, dtype=float)
    mid = float(((c > 0.25) & (c < 0.6)).mean())
    return float(0.7 * mid + 0.3 * (1.0 - float(c.max())))


def k_center_greedy(
    emb: np.ndarray,
    candidates: np.ndarray,
    k: int,
    seed: int = 0,
) -> list[int]:
    """Greedy k-center coreset selection over candidate embedding indices."""
    if len(candidates) == 0 or k <= 0:
        return []
    if len(candidates) <= k:
        return [int(x) for x in candidates]

    rng = np.random.default_rng(seed)
    first = int(rng.choice(candidates))
    chosen = [first]
    d = np.linalg.norm(emb[candidates] - emb[first], axis=1)
    for _ in range(k - 1):
        next_pos = int(d.argmax())
        idx = int(candidates[next_pos])
        if idx in chosen:
            break
        chosen.append(idx)
        d = np.minimum(d, np.linalg.norm(emb[candidates] - emb[idx], axis=1))
    return chosen


def select_for_review(
    records: list[dict],
    emb: np.ndarray,
    novelty: np.ndarray | list[float],
    budget: int = 200,
    w: tuple[float, float, float] = (0.5, 0.3, 0.2),
    seed: int = 0,
) -> list[int]:
    """Rank prediction records by uncertainty + novelty + shadow disagreement, then diversify."""
    if not records or budget <= 0:
        return []
    u = np.array([uncertainty_score(r.get("conf", [])) for r in records], dtype=float)
    nov = np.asarray(novelty, dtype=float)
    dis = np.array(
        [
            float(len(r.get("shadow", {}).get("cls", r.get("cls", []))) != len(r.get("cls", [])))
            for r in records
        ],
        dtype=float,
    )
    score = w[0] * u + w[1] * nov + w[2] * dis
    top = np.argsort(-score)[: min(len(records), budget * 3)]
    return k_center_greedy(emb, top, min(budget, len(records)), seed=seed)
