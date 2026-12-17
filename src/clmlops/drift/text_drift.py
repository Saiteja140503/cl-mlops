"""Track B: LLM prompt, topic, novelty, and output-behaviour drift detection."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np
from sklearn.cluster import KMeans

from clmlops.drift.stats import (
    domain_classifier_auc,
    js_categorical,
    ks_features,
    mmd_permutation_test,
)

REFUSAL = re.compile(r"\b(I can(?:not|'t) help|I'm unable to|I won't)\b", re.I)
CODE = re.compile(r"```|def |class |SELECT |\{\s*\"")


def descriptors(texts: list[str]) -> dict[str, list[float]]:
    """Compute lightweight T1 text descriptors for prompts."""
    return {
        "n_chars": [float(len(t)) for t in texts],
        "n_words": [float(len(t.split())) for t in texts],
        "has_code": [float(bool(CODE.search(t))) for t in texts],
        "digit_ratio": [sum(c.isdigit() for c in t) / max(len(t), 1) for t in texts],
        "non_ascii_ratio": [sum(ord(c) > 127 for c in t) / max(len(t), 1) for t in texts],
    }


class TopicModel:
    """k-means over reference embeddings; novelty = distance beyond reference 95th percentile."""

    def __init__(self, k: int = 20, seed: int = 0):
        self.k = k
        self.seed = seed
        self.km: KMeans | None = None
        self.radius: float = 0.0

    def fit(self, ref_emb: np.ndarray, q: float = 0.95) -> TopicModel:
        k = min(self.k, max(1, len(ref_emb)))
        self.km = KMeans(n_clusters=k, n_init=10, random_state=self.seed)
        self.km.fit(ref_emb)
        d = self.km.transform(ref_emb).min(axis=1)
        self.radius = float(np.quantile(d, q))
        return self

    def profile(self, emb: np.ndarray) -> dict:
        if self.km is None:
            raise RuntimeError("TopicModel must be fitted before calling profile()")
        d = self.km.transform(emb)
        labels = d.argmin(axis=1)
        novel_mask = d.min(axis=1) > self.radius
        return {
            "hist": {int(c): int((labels == c).sum()) for c in np.unique(labels)},
            "novelty_rate": float(novel_mask.mean()) if len(emb) else 0.0,
            "novel_idx": np.where(novel_mask)[0].tolist(),
        }


def text_drift(
    ref_prompts: list[str],
    cur_prompts: list[str],
    ref_outputs: list[str] | None = None,
    cur_outputs: list[str] | None = None,
    encoder: str = "sentence-transformers/all-MiniLM-L6-v2",
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    k_topics: int = 20,
) -> dict:
    """Compute T1-T4 LLM drift signals and surface novel examples for annotation."""
    if encode_fn is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(encoder)
        def encode_fn(texts):
            return model.encode(texts, normalize_embeddings=True, batch_size=64)

    R = np.asarray(encode_fn(ref_prompts), dtype=float)
    C = np.asarray(encode_fn(cur_prompts), dtype=float)

    topics = TopicModel(k=k_topics).fit(R)
    ref_t, cur_t = topics.profile(R), topics.profile(C)

    report: dict = {
        "descriptors": ks_features(descriptors(ref_prompts), descriptors(cur_prompts)),
        "embeddings": {
            **{f"mmd_{k}": v for k, v in mmd_permutation_test(R, C).items()},
            "auc": domain_classifier_auc(R, C),
        },
        "topics": {
            "js": js_categorical(ref_t["hist"], cur_t["hist"]),
            "novelty_rate": cur_t["novelty_rate"],
            "baseline_novelty": 0.05,
            "novel_ratio": cur_t["novelty_rate"] / 0.05,
            "novel_examples": [cur_prompts[i] for i in cur_t["novel_idx"][:20]],
        },
    }

    if ref_outputs and cur_outputs:
        rr = float(np.mean([bool(REFUSAL.search(o)) for o in ref_outputs]))
        cr = float(np.mean([bool(REFUSAL.search(o)) for o in cur_outputs]))
        report["outputs"] = {
            "length": ks_features(
                {"len": [float(len(o)) for o in ref_outputs]},
                {"len": [float(len(o)) for o in cur_outputs]},
            )["len"],
            "refusal_rate_ref": rr,
            "refusal_rate_cur": cr,
            "refusal_delta": cr - rr,
        }
    return report
