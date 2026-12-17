"""Statistical two-sample tests and divergence metrics for drift detection."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    """Compute Population Stability Index using reference quantile bins."""
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    c = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def ks_features(ref: dict[str, list[float]], cur: dict[str, list[float]], alpha: float = 0.05) -> dict:
    """Run two-sample KS test with Bonferroni correction and PSI per feature."""
    k = max(1, len(ref))
    out: dict[str, dict] = {}
    for name in ref:
        r_arr = np.asarray(ref[name], dtype=float)
        c_arr = np.asarray(cur[name], dtype=float)
        if len(r_arr) == 0 or len(c_arr) == 0:
            out[name] = {"ks": 0.0, "p": 1.0, "psi": 0.0, "drift": False}
            continue
        stat, p = ks_2samp(r_arr, c_arr)
        out[name] = {
            "ks": float(stat),
            "p": float(p),
            "psi": psi(r_arr, c_arr),
            "drift": bool(p < alpha / k),
        }
    return out


def reduce_pca(ref: np.ndarray, cur: np.ndarray, n_components: int = 64, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA on reference embeddings and transform both reference and current."""
    dim = min(n_components, ref.shape[1], ref.shape[0])
    if dim < 2 or ref.shape[1] <= dim:
        return ref, cur
    pca = PCA(n_components=dim, random_state=seed)
    return pca.fit_transform(ref), pca.transform(cur)


def mmd_permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 500,
    max_n: int = 1000,
    seed: int = 0,
) -> dict:
    """Unbiased RBF-kernel MMD^2 permutation test."""
    if len(X) < 2 or len(Y) < 2:
        return {"mmd2": 0.0, "p": 1.0}
    rng = np.random.default_rng(seed)
    X = X[rng.choice(len(X), min(len(X), max_n), replace=False)]
    Y = Y[rng.choice(len(Y), min(len(Y), max_n), replace=False)]
    Z = np.vstack([X, Y])
    m = len(X)
    sq = np.sum(Z**2, axis=1)
    D = np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0.0)
    triu = D[np.triu_indices_from(D, k=1)]
    sigma2 = float(np.median(triu))
    if sigma2 <= 1e-12:
        sigma2 = 1.0
    K = np.exp(-D / sigma2)

    def mmd2(ix: np.ndarray, iy: np.ndarray) -> float:
        Kxx = K[np.ix_(ix, ix)]
        Kyy = K[np.ix_(iy, iy)]
        Kxy = K[np.ix_(ix, iy)]
        a, b = len(ix), len(iy)
        return float(
            (Kxx.sum() - np.trace(Kxx)) / (a * (a - 1))
            + (Kyy.sum() - np.trace(Kyy)) / (b * (b - 1))
            - 2 * Kxy.mean()
        )

    idx = np.arange(len(Z))
    observed = mmd2(idx[:m], idx[m:])
    null = []
    for _ in range(n_perm):
        perm = rng.permutation(idx)
        null.append(mmd2(perm[:m], perm[m:]))
    p_value = (float(np.sum(np.array(null) >= observed)) + 1.0) / (n_perm + 1.0)
    return {"mmd2": float(observed), "p": float(p_value)}


def domain_classifier_auc(X: np.ndarray, Y: np.ndarray, seed: int = 0) -> float:
    """5-fold cross-validated ROC-AUC of a logistic domain classifier."""
    if len(X) < 5 or len(Y) < 5:
        return 0.5
    Z = np.vstack([X, Y])
    t = np.r_[np.zeros(len(X)), np.ones(len(Y))]
    cv = min(5, len(X), len(Y))
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    return float(cross_val_score(clf, Z, t, cv=cv, scoring="roc_auc").mean())


def domain_novelty_scores(X_ref: np.ndarray, Y_cur: np.ndarray, seed: int = 0) -> np.ndarray:
    """Return P(current) domain-classifier scores for each sample in Y_cur."""
    if len(X_ref) == 0 or len(Y_cur) == 0:
        return np.zeros(len(Y_cur), dtype=float)
    Z = np.vstack([X_ref, Y_cur])
    t = np.r_[np.zeros(len(X_ref)), np.ones(len(Y_cur))]
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(Z, t)
    return clf.predict_proba(Y_cur)[:, 1]


def js_categorical(ref_counts: dict, cur_counts: dict) -> float:
    """Jensen-Shannon divergence (base 2, bounded [0, 1]) between categorical counts."""
    keys = sorted(set(ref_counts) | set(cur_counts))
    if not keys:
        return 0.0
    r = np.array([ref_counts.get(k, 0) for k in keys], dtype=float) + 1e-9
    c = np.array([cur_counts.get(k, 0) for k in keys], dtype=float) + 1e-9
    return float(jensenshannon(r / r.sum(), c / c.sum(), base=2))
