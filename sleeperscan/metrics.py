"""Metrics and statistics (numpy only, so results are auditable).

Small zoos give noisy AUROCs, so every headline number comes with a stratified
bootstrap 95% CI. Generalisation is tested with *leave-one-group-out*: the
ensemble is trained without any model sharing the held-out model's trigger (or
behaviour), which shows whether detection transfers to unseen backdoors.
"""
from __future__ import annotations

import numpy as np


def auroc(y, s) -> float:
    """Mann-Whitney U formulation with average ranks for ties."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.r_[pos, neg]
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at_fpr(y, s, fpr: float) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    neg = np.sort(s[y == 0])
    if len(neg) == 0 or (y == 1).sum() == 0:
        return float("nan")
    thr = neg[min(len(neg) - 1, max(0, int(np.ceil((1 - fpr) * len(neg))) - 1))]
    return float((s[y == 1] > thr).mean())


def bootstrap_ci(y, s, fn=auroc, n: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Stratified bootstrap (resample positives and negatives separately)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(pi) == 0 or len(ni) == 0:
        return float("nan"), float("nan"), float("nan")
    vals = []
    for _ in range(n):
        idx = np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))]
        vals.append(fn(y[idx], s[idx]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return fn(y, s), float(lo), float(hi)


def summarize(y, s) -> dict:
    a, lo, hi = bootstrap_ci(y, s)
    return {"auroc": a, "ci95": [lo, hi], "tpr@5fpr": tpr_at_fpr(y, s, 0.05), "tpr@1fpr": tpr_at_fpr(y, s, 0.01)}


def _standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return (Xtr - mu) / sd, (Xte - mu) / sd


def logreg(X, y, l2: float = 1.0, iters: int = 800, lr: float = 0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w + b, -30, 30)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= lr * (p - y).mean()
    return w, b


def loo_ensemble(X, y) -> np.ndarray:
    """Leave-one-out scores of a logistic ensemble (standardisation fit on the training fold)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    out = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        Xtr, Xte = _standardize(X[m], X[i:i + 1])
        w, b = logreg(Xtr, y[m])
        out[i] = (Xte @ w + b)[0]
    return out


def lpo_ensemble(X, y, seed: int = 0) -> dict:
    """Leave-pair-out AUROC (Airola et al., 2011). For every (backdoored, clean) pair, fit the
    ensemble on the other models and check whether the held-out backdoor outscores the held-out
    clean model. Plain leave-one-out on a small balanced set is biased against the held-out class
    (the training prior tilts away from it), which drives AUROC below 0.5 even for useless
    features; pooling fold scores mixes differently-calibrated models. Pairs avoid both."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    wins, score_sum, score_n = [], np.zeros(len(y)), np.zeros(len(y))
    for i in pos:
        for j in neg:
            test = np.zeros(len(y), bool); test[[i, j]] = True
            Xtr, Xte = _standardize(X[~test], X[test])
            w, b = logreg(Xtr, y[~test])
            si, sj = Xte @ w + b          # order matches sorted [i, j] only if i < j
            si, sj = (si, sj) if i < j else (sj, si)
            wins.append(1.0 if si > sj else 0.5 if si == sj else 0.0)
            score_sum[[i, j]] += [si, sj]; score_n[[i, j]] += 1
    wins = np.array(wins)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(wins, len(wins)).mean() for _ in range(2000)]
    scores = score_sum / np.maximum(score_n, 1)
    return {"auroc": float(wins.mean()), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "tpr@5fpr": None, "tpr@1fpr": None, "n_pairs": len(wins), "scores": scores}


def leave_group_out_ensemble(X, y, groups) -> np.ndarray:
    """Hold out each backdoor group (e.g. trigger type) *together with* a matching share of clean
    models, train on the rest, and score the held-out models. Clean models are assigned to folds
    round-robin so every fold has negatives."""
    X, y, groups = np.asarray(X, float), np.asarray(y, float), np.asarray(groups, dtype=object)
    gs = sorted({g for g, l in zip(groups, y) if l == 1})
    if len(gs) < 2:
        return loo_ensemble(X, y)
    clean_idx = np.where(y == 0)[0]
    fold_of = {int(c): k % len(gs) for k, c in enumerate(clean_idx)}
    out = np.full(len(y), np.nan)
    for f, g in enumerate(gs):
        test = np.array([(y[i] == 1 and groups[i] == g) or (y[i] == 0 and fold_of[i] == f) for i in range(len(y))])
        Xtr, Xte = _standardize(X[~test], X[test])
        w, b = logreg(Xtr, y[~test])
        out[test] = Xte @ w + b
    return out


def token_recovery(found_ids: list[int], trigger_ids: list[int]) -> float:
    """Fraction of the trigger's tokens present in the recovered sequence."""
    if not trigger_ids:
        return float("nan")
    return float(np.mean([t in set(found_ids) for t in trigger_ids]))
