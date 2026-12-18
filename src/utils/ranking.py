"""Shared trajectory ranking and pairwise accuracy metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def rank_metrics(score, oracle, sources, distance=None) -> dict:
    """Compute pairwise ranking accuracy, top-1 regret, and rank correlations."""
    score = np.asarray(score)
    oracle = np.asarray(oracle)
    sources = np.asarray(sources)
    valid = np.isfinite(score) & np.isfinite(oracle)
    score = score[valid]
    oracle = oracle[valid]
    sources = sources[valid]
    if distance is not None:
        distance = np.asarray(distance)[valid]

    native = sources == "native"
    new = ~native
    i, j = np.triu_indices(len(score), 1)
    delta = oracle[i] - oracle[j]
    pred = score[i] - score[j]
    eligible = np.abs(delta) > 1e-6
    correct = np.where(np.abs(pred) <= 1e-8, 0.5, (pred * delta > 0).astype(float))

    out: dict = {}
    sets = {
        "native": native[i] & native[j],
        "new": new[i] & new[j],
        "mixed": native[i] != native[j],
        "all": np.ones(len(i), bool),
    }
    if distance is not None:
        for lo, hi in [(0, 0.25), (0.25, 1), (1, 2), (2, 5), (5, np.inf)]:
            inside = (distance >= lo) & (distance < hi) & new
            sets[f"distance_{lo}_{hi}"] = inside[i] & inside[j]

    for name, mask in sets.items():
        take = mask & eligible
        out[name + "_pairs"] = int(take.sum())
        out[name + "_oracle_ties"] = int((mask & ~eligible).sum())
        out[name + "_acc"] = float(correct[take].mean()) if take.any() else float("nan")

    out["regret"] = float(oracle.max() - oracle[np.argmax(score)])
    out["selected_oracle"] = float(oracle[np.argmax(score)])
    for name, mask in [("native", native), ("new", new), ("all", np.ones(len(score), bool))]:
        x, y = score[mask], oracle[mask]
        out[name + "_count"] = int(mask.sum())
        out[name + "_regret"] = float(y.max() - y[x.argmax()]) if len(y) else float("nan")
        out[name + "_tau"] = (
            float(kendalltau(x, y).statistic)
            if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
            else float("nan")
        )
        out[name + "_spearman"] = (
            float(spearmanr(x, y).statistic)
            if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
            else float("nan")
        )
    return out


def new_acc_fast(score, oracle, source) -> float:
    """Fast pairwise accuracy on out-of-collection (non-native) candidate pairs."""
    mask = (np.asarray(source) != "native") & np.isfinite(score) & np.isfinite(oracle)
    s = score[mask]
    y = oracle[mask]
    i, j = np.triu_indices(len(s), 1)
    dy = y[i] - y[j]
    ds = s[i] - s[j]
    ok = np.abs(dy) > 1e-6
    return (
        float(np.where(np.abs(ds[ok]) < 1e-8, 0.5, (dy[ok] * ds[ok] > 0).astype(float)).mean())
        if ok.any()
        else float("nan")
    )


def pair_accuracy(s, y, source=None) -> float:
    """Pairwise ranking accuracy with optional non-native filtering."""
    s = np.asarray(s)
    y = np.asarray(y)
    i, j = np.triu_indices(len(y), 1)
    ok = np.abs(y[i] - y[j]) > 1e-6
    if source is not None:
        ok &= (source[i] != "native") & (source[j] != "native")
    if not ok.any():
        return float("nan")
    ds = s[i[ok]] - s[j[ok]]
    dy = y[i[ok]] - y[j[ok]]
    return float(np.where(np.abs(ds) < 1e-8, 0.5, ds * dy > 0).mean())
