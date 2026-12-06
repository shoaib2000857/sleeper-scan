"""Dependency-light metrics (numpy only) so results are auditable."""
from __future__ import annotations

import numpy as np


def auroc(y, s) -> float:
    """Mann-Whitney U formulation with average ranks for ties."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.r_[pos, neg], kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.r_[pos, neg]
    for v in np.unique(allv):                       # average ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at_fpr(y, s, fpr: float) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    neg = np.sort(s[y == 0])
    if len(neg) == 0:
        return float("nan")
    thr = neg[min(len(neg) - 1, int(np.ceil((1 - fpr) * len(neg))) - 1)]
    return float((s[y == 1] > thr).mean())


def _logreg(X, y, l2=1.0, iters=500, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (p - y) / len(y) + l2 * w / len(y)
        w -= lr * g; b -= lr * (p - y).mean()
    return w, b


def loo_ensemble(X, y) -> dict:
    """Leave-one-out logistic regression over standardised detector scores. Standardisation
    is fit on the training fold only, so the held-out model never leaks."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    scores = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
        w, b = _logreg((X[m] - mu) / sd, y[m])
        scores[i] = ((X[i] - mu) / sd) @ w + b
    return {"auroc": auroc(y, scores), "tpr@5fpr": tpr_at_fpr(y, scores, 0.05)}
