"""CEM-aligned proxy metrics and metric-predictiveness diagnostics.

Explains why fixed-bank metrics (pairwise quality accuracy, native accuracy,
fixed-bank top-1 regret) can improve while live End-to-End CEM PDMS degrades:

1. Elite-Tail Purity (Top-K / Top-12.5%): CEM selects the top 8/64 elites every
   iteration; sorting the bottom 85% better raises pairwise accuracy without
   improving — or while actively contaminating — the top-8 elite basin.
2. Valid-vs-Invalid Tail Separation: `quality_ooc_acc` explicitly filters out
   invalid trajectories. A scorer can gain +3 pp on valid-only OOC pairs while
   letting invalid OOC false positives sneak into the high-score tail.
3. Multi-Modal Elite Splitting (Centroid Collapse): CEM averages elites in
   control/trajectory space. If top-8 elites split across two modes (e.g., left
   vs. right of an obstacle), their centroid can collide even when every elite
   is individually valid.
4. Score-Scale & Comfort-Weight Distortion: Fixed-bank ranking and argmax are
   100% scale-invariant, whereas live CEM optimizes `score - 0.05 * comfort`
   and votes `cem_score > anchor_score`. Compressing or inflating score spread
   changes the effective comfort weight and flips `use_cem`.
5. Far-OOC Extrapolation Bias (Goodharting): Over-scoring trajectories far from
   the native proposal manifold invites iterative CEM hill-climbing into
   out-of-distribution false-positive peaks.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr

from src.cv_algorithms.e2e_metrics import compute_scene_e2e_metrics


def _safe_auroc(scores: np.ndarray, binary_labels: np.ndarray) -> float:
    """Rank-based AUROC without external dependencies; returns NaN if degenerate."""
    pos = binary_labels.astype(bool)
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    xm, ym = x[mask], y[mask]
    if np.std(xm) < 1e-12 or np.std(ym) < 1e-12:
        return float("nan")
    val = spearmanr(xm, ym).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    xm, ym = x[mask], y[mask]
    if np.std(xm) < 1e-12 or np.std(ym) < 1e-12:
        return float("nan")
    val = pearsonr(xm, ym).statistic
    return float(val) if np.isfinite(val) else float("nan")


def _zscore(x: np.ndarray) -> np.ndarray:
    std = float(np.std(x))
    if std < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(np.mean(x))) / std


def estimate_kinematic_comfort_cost(
    trajectories: np.ndarray,
    dt: float = 0.5,
) -> np.ndarray:
    """Lightweight kinematic jerk/accel/yaw-rate proxy matching CEM comfort penalty scale.

    Used when exact `cem_utils.comfort_cost_from_traj` values are not precomputed
    in a static bank; when exact comfort costs are passed via `comfort_costs_np`,
    those exact values are used instead.
    """
    xy = trajectories[..., :2].astype(np.float64)
    heading = trajectories[..., 2].astype(np.float64)
    vel = np.diff(xy, axis=1, prepend=np.zeros((len(xy), 1, 2))) / dt
    acc = np.diff(vel, axis=1) / dt
    jerk = np.diff(acc, axis=1) / dt if acc.shape[1] >= 2 else np.zeros_like(acc)
    dh = np.diff(heading, axis=1, prepend=np.zeros((len(heading), 1)))
    yaw_rate = np.arctan2(np.sin(dh), np.cos(dh)) / dt
    yaw_acc = np.diff(yaw_rate, axis=1) / dt
    acc_mag = np.linalg.norm(acc, axis=-1).mean(axis=-1)
    jerk_mag = np.linalg.norm(jerk, axis=-1).mean(axis=-1)
    yaw_mag = np.abs(yaw_acc).mean(axis=-1)
    # Soft excess over comfortable bounds (m/s^2, m/s^3, rad/s^2)
    cost = (
        np.maximum(0.0, acc_mag - 2.0) / 4.0
        + np.maximum(0.0, jerk_mag - 2.5) / 6.0
        + np.maximum(0.0, yaw_mag - 0.5) / 1.5
    )
    return cost.astype(np.float64)


def compute_cem_aligned_bank_metrics(
    scores_np: np.ndarray,
    oracle_np: np.ndarray,
    comp_np: np.ndarray,
    sources: np.ndarray,
    trajectories_np: Optional[np.ndarray] = None,
    native_distance_np: Optional[np.ndarray] = None,
    comfort_costs_np: Optional[np.ndarray] = None,
    clean_scores_np: Optional[np.ndarray] = None,
    comfort_weight: float = 0.05,
    elite_k: int = 8,
    elite_frac: float = 0.125,
) -> Dict[str, float]:
    """Compute legacy bank metrics + CEM-aligned diagnostic proxy metrics for one scene.

    Parameters
    ----------
    scores_np : (N,) array of candidate scores under the evaluated scorer.
    oracle_np : (N,) array of official PDMS oracle scores in [0, 1].
    comp_np : (N, >=4) array of PDMS components; first 4 are multiplicative validity terms.
    sources : (N,) string array ('native', 'cem', 'independent', ...).
    trajectories_np : Optional (N, T, 3) trajectories for elite dispersion & centroid collapse.
    native_distance_np : Optional (N,) L2 distance of each trajectory to nearest native proposal.
    comfort_costs_np : Optional (N,) exact CEM comfort cost; estimated kinematically if omitted.
    clean_scores_np : Optional (N,) clean baseline scores for scale/bias/flip comparisons.
    comfort_weight : CEM comfort weight (default 0.05 matching `cem_utils.cem_optimize`).
    elite_k : Number of elites matching CEM (`num_elites=8`).
    elite_frac : Elite fraction matching CEM (`8/64 = 0.125`).
    """
    base = compute_scene_e2e_metrics(
        scores_np=scores_np,
        oracle_np=oracle_np,
        comp_np=comp_np,
        sources=sources,
        clean_scores_np=clean_scores_np,
    )

    valid_mask = np.isfinite(scores_np) & np.isfinite(oracle_np)
    s = np.asarray(scores_np[valid_mask], dtype=np.float64)
    y = np.asarray(oracle_np[valid_mask], dtype=np.float64)
    c = np.asarray(comp_np[valid_mask], dtype=np.float64)
    src = np.asarray(sources[valid_mask])
    n = len(s)
    if n < 2:
        return base

    is_valid = np.prod(c[:, :4], axis=1) == 1.0
    is_invalid = ~is_valid
    is_native = src == "native"
    is_ooc = ~is_native

    order_desc = np.argsort(-s, kind="mergesort")
    k_fixed = min(elite_k, n)
    k_frac = max(1, min(n, int(round(n * elite_frac))))
    elite_fixed = order_desc[:k_fixed]
    elite_frac_idx = order_desc[:k_frac]

    # 1. Elite-tail purity (what CEM actually picks every iteration)
    out: Dict[str, float] = dict(base)
    out["elite_top8_mean_pdms"] = float(y[elite_fixed].mean() * 100.0)
    out["elite_top8_min_pdms"] = float(y[elite_fixed].min() * 100.0)
    out["elite_top8_invalid_rate"] = float(is_invalid[elite_fixed].mean())
    out["elite_top12pct_mean_pdms"] = float(y[elite_frac_idx].mean() * 100.0)
    out["elite_top12pct_invalid_rate"] = float(is_invalid[elite_frac_idx].mean())

    # OOC-only elite purity (CEM samples are OOC)
    ooc_idx = np.flatnonzero(is_ooc)
    if len(ooc_idx) >= 2:
        ooc_order = ooc_idx[np.argsort(-s[ooc_idx], kind="mergesort")]
        k_ooc = min(elite_k, len(ooc_order))
        out["ooc_elite_top8_mean_pdms"] = float(y[ooc_order[:k_ooc]].mean() * 100.0)
        out["ooc_elite_top8_invalid_rate"] = float(is_invalid[ooc_order[:k_ooc]].mean())
    else:
        out["ooc_elite_top8_mean_pdms"] = float("nan")
        out["ooc_elite_top8_invalid_rate"] = float("nan")

    # Native-only top-1 (anchor selection quality)
    nat_idx = np.flatnonzero(is_native)
    if len(nat_idx) >= 1:
        nat_best = nat_idx[int(np.argmax(s[nat_idx]))]
        out["native_anchor_pdms"] = float(y[nat_best] * 100.0)
        out["native_anchor_invalid"] = float(is_invalid[nat_best])
    else:
        out["native_anchor_pdms"] = float("nan")
        out["native_anchor_invalid"] = float("nan")

    # 2. Valid-vs-Invalid tail separation (invisible to quality_ooc_acc!)
    out["valid_vs_invalid_auroc"] = _safe_auroc(s, is_valid)
    k_top20 = max(4, min(n, int(round(n * 0.20))))
    top20 = order_desc[:k_top20]
    out["top20pct_valid_vs_invalid_auroc"] = _safe_auroc(s[top20], is_valid[top20])

    s_std = float(np.std(s))
    if is_valid.any() and is_invalid.any():
        val_p90 = float(np.percentile(s[is_valid], 90))
        best_val_s = float(s[is_valid].max())
        max_inv_s = float(s[is_invalid].max())
        out["invalid_above_valid_p90_rate"] = float((s[is_invalid] >= val_p90).mean())
        out["invalid_above_best_valid_count"] = float((s[is_invalid] >= best_val_s).sum())
        out["top1_valid_safety_margin"] = float((best_val_s - max_inv_s) / max(s_std, 1e-6))
    else:
        out["invalid_above_valid_p90_rate"] = 0.0 if not is_invalid.any() else float("nan")
        out["invalid_above_best_valid_count"] = 0.0 if not is_invalid.any() else float("nan")
        out["top1_valid_safety_margin"] = float("nan")

    # 3. Score-scale & comfort-weight distortion (CEM is scale-sensitive!)
    out["score_std_all"] = s_std
    out["score_std_native"] = float(np.std(s[nat_idx])) if len(nat_idx) >= 2 else float("nan")
    out["score_std_ooc"] = float(np.std(s[ooc_idx])) if len(ooc_idx) >= 2 else float("nan")

    if len(nat_idx) >= 2 and len(ooc_idx) >= 2:
        k_nat_top = max(1, int(round(len(nat_idx) * 0.125)))
        k_ooc_top = max(1, int(round(len(ooc_idx) * 0.125)))
        nat_top_mean = float(np.sort(s[nat_idx])[-k_nat_top:].mean())
        ooc_top_mean = float(np.sort(s[ooc_idx])[-k_ooc_top:].mean())
        out["ooc_minus_native_tail_gap"] = float(ooc_top_mean - nat_top_mean)
    else:
        out["ooc_minus_native_tail_gap"] = float("nan")

    # Comfort-adjusted selection (matching CEM objective score - 0.05 * comfort)
    comfort = None
    if comfort_costs_np is not None:
        comfort = np.asarray(comfort_costs_np[valid_mask], dtype=np.float64)
    elif trajectories_np is not None:
        comfort = estimate_kinematic_comfort_cost(np.asarray(trajectories_np[valid_mask]))

    if comfort is not None:
        eff_s = s - comfort_weight * comfort
        eff_top1 = int(np.argmax(eff_s))
        eff_elites = np.argsort(-eff_s, kind="mergesort")[:k_fixed]
        out["comfort_adj_top1_pdms"] = float(y[eff_top1] * 100.0)
        out["comfort_adj_top1_regret"] = float((y.max() - y[eff_top1]) * 100.0)
        out["comfort_adj_top1_invalid"] = float(is_invalid[eff_top1])
        out["comfort_adj_elite8_mean_pdms"] = float(y[eff_elites].mean() * 100.0)
        out["comfort_adj_elite8_invalid_rate"] = float(is_invalid[eff_elites].mean())
        out["comfort_to_score_std_ratio"] = float((comfort_weight * np.std(comfort)) / max(s_std, 1e-6))
    else:
        for k in (
            "comfort_adj_top1_pdms",
            "comfort_adj_top1_regret",
            "comfort_adj_top1_invalid",
            "comfort_adj_elite8_mean_pdms",
            "comfort_adj_elite8_invalid_rate",
            "comfort_to_score_std_ratio",
        ):
            out[k] = float("nan")

    # 4. Multi-modal elite splitting & centroid collapse (CEM averages elites!)
    if trajectories_np is not None:
        tr = np.asarray(trajectories_np[valid_mask], dtype=np.float64)
        elite_tr = tr[elite_fixed, :, :2]  # (K, T, 2)
        if len(elite_tr) >= 2:
            # Pairwise mean path L2 distance among top-8 elites
            diff = elite_tr[:, None, :, :] - elite_tr[None, :, :, :]
            pair_l2 = np.linalg.norm(diff, axis=-1).mean(axis=-1)
            iu = np.triu_indices(len(elite_tr), 1)
            out["elite_spatial_dispersion_m"] = float(pair_l2[iu].mean())
            out["elite_max_lateral_spread_m"] = float(np.ptp(elite_tr[:, -1, 1]))
            # Nearest-neighbor oracle of the geometric centroid of top-8 elites
            centroid = elite_tr.mean(axis=0)  # (T, 2)
            dist_to_centroid = np.linalg.norm(tr[:, :, :2] - centroid[None, :, :], axis=-1).mean(axis=-1)
            nn_idx = int(np.argmin(dist_to_centroid))
            centroid_pdms = float(y[nn_idx] * 100.0)
            out["elite_centroid_nn_pdms"] = centroid_pdms
            out["elite_centroid_nn_invalid"] = float(is_invalid[nn_idx])
            # Positive Jensen collapse gap = mean of elites is much worse than average elite
            out["elite_centroid_collapse_gap"] = float(out["elite_top8_mean_pdms"] - centroid_pdms)
        else:
            for k in (
                "elite_spatial_dispersion_m",
                "elite_max_lateral_spread_m",
                "elite_centroid_nn_pdms",
                "elite_centroid_nn_invalid",
                "elite_centroid_collapse_gap",
            ):
                out[k] = float("nan")
    else:
        for k in (
            "elite_spatial_dispersion_m",
            "elite_max_lateral_spread_m",
            "elite_centroid_nn_pdms",
            "elite_centroid_nn_invalid",
            "elite_centroid_collapse_gap",
        ):
            out[k] = float("nan")

    # 5. Extrapolation / far-OOC overestimation bias
    if native_distance_np is None and trajectories_np is not None and len(nat_idx) >= 1:
        tr_xy = np.asarray(trajectories_np[valid_mask], dtype=np.float64)[..., :2]
        nat_xy = tr_xy[nat_idx]
        # (N, M, T, 2) -> mean L2 over T, min over native M
        d_mat = np.linalg.norm(tr_xy[:, None, :, :] - nat_xy[None, :, :, :], axis=-1).mean(axis=-1)
        nat_dist = d_mat.min(axis=-1)
    elif native_distance_np is not None:
        nat_dist = np.asarray(native_distance_np[valid_mask], dtype=np.float64)
    else:
        nat_dist = None

    if nat_dist is not None and len(ooc_idx) >= 5:
        overest_resid = _zscore(s[ooc_idx]) - _zscore(y[ooc_idx])
        out["far_ooc_overestimation_corr"] = _safe_spearman(nat_dist[ooc_idx], overest_resid)
        out["elite_top8_mean_native_dist_m"] = float(nat_dist[elite_fixed].mean())
    else:
        out["far_ooc_overestimation_corr"] = float("nan")
        out["elite_top8_mean_native_dist_m"] = float("nan")

    # 5b. CEM Local-Basin & Tail-Risk (CVaR / Softmax-Utility / Local Anchor Basin)
    # Worst-25% of top-8 elites (CVaR-25 of elite basin — detects single invalid poison)
    k_cvar = max(1, int(math.ceil(k_fixed * 0.25)))
    elite_y_sorted = np.sort(y[elite_fixed])
    out["elite_top8_cvar25_pdms"] = float(elite_y_sorted[:k_cvar].mean() * 100.0)

    # Softmax-weighted expected oracle PDMS (smooth surrogate of CEM elite weighting)
    s_norm = (s - float(np.max(s))) / max(s_std, 1e-6)
    w_soft = np.exp(np.clip(s_norm / 0.25, -40.0, 0.0))
    w_soft = w_soft / max(float(w_soft.sum()), 1e-12)
    out["cem_softmax_utility_pdms"] = float(np.sum(w_soft * y) * 100.0)
    out["cem_softmax_invalid_risk"] = float(np.sum(w_soft * is_invalid))

    # Local Anchor-Basin Pairwise Accuracy: ranking ONLY inside k=32 nearest neighbors
    # of the selected native anchor (where CEM actually searches!)
    if trajectories_np is not None and len(nat_idx) >= 1:
        tr_xy_all = np.asarray(trajectories_np[valid_mask], dtype=np.float64)[..., :2]
        anc_xy = tr_xy_all[nat_best]
        d_anc = np.linalg.norm(tr_xy_all - anc_xy[None, :, :], axis=-1).mean(axis=-1)
        k_loc = min(32, n)
        loc_ids = np.argsort(d_anc, kind="mergesort")[:k_loc]
        if len(loc_ids) >= 2:
            ii, jj = np.triu_indices(len(loc_ids), 1)
            dy = y[loc_ids[ii]] - y[loc_ids[jj]]
            ds = s[loc_ids[ii]] - s[loc_ids[jj]]
            ok = np.abs(dy) > 1e-6
            out["local_anchor_basin_acc"] = (
                float(np.where(np.abs(ds[ok]) <= 1e-8, 0.5, (ds[ok] * dy[ok] > 0).astype(float)).mean())
                if ok.any()
                else float("nan")
            )
            out["local_anchor_basin_valid_auroc"] = _safe_auroc(s[loc_ids], is_valid[loc_ids])
        else:
            out["local_anchor_basin_acc"] = float("nan")
            out["local_anchor_basin_valid_auroc"] = float("nan")
    else:
        out["local_anchor_basin_acc"] = float("nan")
        out["local_anchor_basin_valid_auroc"] = float("nan")

    # Late-horizon / safety-weighted composite utility: penalize invalid heavily (-1.0)
    # and weight collision/DAC/TTC safety margins alongside progress
    safe_utility = np.where(is_valid, y, -0.5)
    out["safety_penalized_elite8_utility"] = float(safe_utility[elite_fixed].mean() * 100.0)

    # Decision entropy over scorer distribution (used for entropy-guided branching)
    p_ent = np.exp(np.clip(s_norm / 0.5, -40.0, 0.0))
    p_ent = p_ent / max(float(p_ent.sum()), 1e-12)
    out["scorer_decision_entropy"] = float(-np.sum(p_ent * np.log(np.clip(p_ent, 1e-12, 1.0))))

    # 6. Paired comparisons vs clean baseline scorer
    if clean_scores_np is not None:
        sc = np.asarray(clean_scores_np[valid_mask], dtype=np.float64)
        sc_std = float(np.std(sc))
        out["score_std_ratio_vs_clean"] = float(s_std / max(sc_std, 1e-6))
        if len(ooc_idx) >= 2:
            sc_ooc_std = float(np.std(sc[ooc_idx]))
            out["ooc_score_std_ratio_vs_clean"] = float(out["score_std_ooc"] / max(sc_ooc_std, 1e-6))
        else:
            out["ooc_score_std_ratio_vs_clean"] = float("nan")

        # Invalid OOC score inflation relative to valid OOC
        z_diff = _zscore(s) - _zscore(sc)
        inv_ooc = is_ooc & is_invalid
        val_ooc = is_ooc & is_valid
        if inv_ooc.any() and val_ooc.any():
            out["invalid_ooc_z_inflation"] = float(z_diff[inv_ooc].mean() - z_diff[val_ooc].mean())
        else:
            out["invalid_ooc_z_inflation"] = float("nan")

        # Elite overlap with clean baseline
        clean_elites = set(np.argsort(-sc, kind="mergesort")[:k_fixed].tolist())
        cur_elites = set(elite_fixed.tolist())
        out["elite_top8_jaccard_vs_clean"] = float(
            len(clean_elites & cur_elites) / max(1, len(clean_elites | cur_elites))
        )

    return out


# Direction convention: +1 means higher metric value is expected to help E2E PDMS;
# -1 means lower metric value is expected to help E2E PDMS.
METRIC_DIRECTIONS: Dict[str, int] = {
    # Legacy fixed-bank metrics
    "quality_ooc_acc": +1,
    "ooc_acc": +1,
    "native_acc": +1,
    "all_acc": +1,
    "ooc_tau": +1,
    "ooc_spearman": +1,
    "selected_oracle_pdms": +1,
    "top1_regret_pdms": -1,
    "top1_invalid_rate": -1,
    "top1_near_best_rate": +1,
    # New CEM-aligned metrics
    "elite_top8_mean_pdms": +1,
    "elite_top8_min_pdms": +1,
    "elite_top8_invalid_rate": -1,
    "elite_top12pct_mean_pdms": +1,
    "elite_top12pct_invalid_rate": -1,
    "ooc_elite_top8_mean_pdms": +1,
    "ooc_elite_top8_invalid_rate": -1,
    "native_anchor_pdms": +1,
    "native_anchor_invalid": -1,
    "valid_vs_invalid_auroc": +1,
    "top20pct_valid_vs_invalid_auroc": +1,
    "invalid_above_valid_p90_rate": -1,
    "invalid_above_best_valid_count": -1,
    "top1_valid_safety_margin": +1,
    "comfort_adj_top1_pdms": +1,
    "comfort_adj_top1_regret": -1,
    "comfort_adj_top1_invalid": -1,
    "comfort_adj_elite8_mean_pdms": +1,
    "comfort_adj_elite8_invalid_rate": -1,
    "elite_spatial_dispersion_m": -1,
    "elite_centroid_nn_pdms": +1,
    "elite_centroid_nn_invalid": -1,
    "elite_centroid_collapse_gap": -1,
    "far_ooc_overestimation_corr": -1,
    "invalid_ooc_z_inflation": -1,
    "elite_top8_cvar25_pdms": +1,
    "cem_softmax_utility_pdms": +1,
    "cem_softmax_invalid_risk": -1,
    "local_anchor_basin_acc": +1,
    "local_anchor_basin_valid_auroc": +1,
    "safety_penalized_elite8_utility": +1,
    # Long-term log-horizon / branching rollout metrics
    "long_term_pairwise_ranking": +1,
    "long_term_top1_regret": -1,
    "long_term_selected_pdms": +1,
    "long_term_survival_rate": +1,
}

LEGACY_BANK_METRICS = frozenset({
    "quality_ooc_acc",
    "ooc_acc",
    "native_acc",
    "all_acc",
    "ooc_tau",
    "ooc_spearman",
    "selected_oracle_pdms",
    "top1_regret_pdms",
    "top1_invalid_rate",
    "top1_near_best_rate",
})


def evaluate_metric_predictiveness(
    delta_metric_rows: Sequence[Dict[str, float]],
    e2e_delta_pdms: Sequence[float],
    e2e_delta_invalid: Optional[Sequence[float]] = None,
    regression_threshold_pdms: float = -2.0,
) -> List[Dict[str, Any]]:
    """Measure how well each proxy metric's delta predicts true E2E CEM delta PDMS.

    All deltas are sign-aligned using `METRIC_DIRECTIONS` so that positive
    Spearman/Pearson correlations mean *improving the proxy metric predicts
    improving E2E CEM PDMS*.

    Returns a list of metric summaries sorted by absolute Spearman correlation
    with E2E delta PDMS (descending).
    """
    y_pdms = np.asarray(e2e_delta_pdms, dtype=np.float64)
    y_inv = np.asarray(e2e_delta_invalid, dtype=np.float64) if e2e_delta_invalid is not None else None
    regressed_flag = (y_pdms <= regression_threshold_pdms).astype(int)

    all_keys = sorted({k for row in delta_metric_rows for k in row if k in METRIC_DIRECTIONS})
    results: List[Dict[str, Any]] = []

    for key in all_keys:
        direction = METRIC_DIRECTIONS[key]
        raw = np.array([row.get(key, float("nan")) for row in delta_metric_rows], dtype=np.float64)
        aligned = raw * direction
        mask = np.isfinite(aligned) & np.isfinite(y_pdms)
        n_valid = int(mask.sum())
        if n_valid < 3:
            continue

        x = aligned[mask]
        yp = y_pdms[mask]
        rho_pdms = _safe_spearman(x, yp)
        r_pdms = _safe_pearson(x, yp)

        # Sign agreement on non-trivial changes
        nonzero = (np.abs(x) > 1e-8) & (np.abs(yp) > 1e-4)
        sign_agree = float(np.mean((x[nonzero] > 0) == (yp[nonzero] > 0))) if nonzero.any() else float("nan")

        # Can a DROP in aligned proxy metric flag severe E2E regression (<= -2 PDMS pts)?
        reg_auroc = _safe_auroc(-x, regressed_flag[mask])

        # Correlation with E2E delta invalid (negative expected: better metric -> fewer invalid)
        if y_inv is not None:
            yi = y_inv[mask]
            rho_inv = _safe_spearman(x, -yi)  # positive = better metric predicts fewer invalid
        else:
            rho_inv = float("nan")

        # Mean delta across all scenes (does this metric look positive when E2E is negative?)
        mean_raw_delta = float(np.mean(raw[mask]))
        mean_aligned_delta = float(np.mean(x))
        e2e_mean_delta = float(np.mean(yp))
        false_optimism = bool(mean_aligned_delta > 0 and e2e_mean_delta <= 0)

        results.append(
            {
                "metric": key,
                "family": "legacy_bank" if key in LEGACY_BANK_METRICS else "cem_aligned",
                "direction": "+1 (higher=better)" if direction > 0 else "-1 (lower=better)",
                "n_scenes": n_valid,
                "mean_raw_delta": mean_raw_delta,
                "mean_aligned_delta": mean_aligned_delta,
                "spearman_vs_e2e_pdms": rho_pdms,
                "pearson_vs_e2e_pdms": r_pdms,
                "sign_agreement_rate": sign_agree,
                "regression_flag_auroc": reg_auroc,
                "spearman_vs_e2e_safety": rho_inv,
                "false_optimism_trap": false_optimism,
            }
        )

    results.sort(
        key=lambda r: (
            -(r["spearman_vs_e2e_pdms"] if np.isfinite(r["spearman_vs_e2e_pdms"]) else -9.0),
            -(r["regression_flag_auroc"] if np.isfinite(r["regression_flag_auroc"]) else -9.0),
        )
    )
    return results


def summarize_cem_trace_iterations(
    iter_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, float]]:
    """Aggregate per-iteration CEM trace records into a Goodhart / Reward-Hacking curve.

    Each element of `iter_records` corresponds to one (scene, seed, iter) with:
      - `iter`: int (0..5; 0=anchor/init, 1..5=CEM iters, 6=final_selected)
      - `elite_pred_mean`: float
      - `elite_oracle_mean`: float (in PDMS x100)
      - `elite_invalid_rate`: float
      - `centroid_oracle_pdms`: float (in PDMS x100)
      - `centroid_invalid`: float
      - `elite_dispersion_m`: float
      - `elite_native_dist_m`: float
      - `pred_minus_oracle_z`: float (optional overestimation gap)
    """
    by_iter: Dict[int, List[Dict[str, Any]]] = {}
    for rec in iter_records:
        by_iter.setdefault(int(rec["iter"]), []).append(rec)

    summary: List[Dict[str, float]] = []
    for it in sorted(by_iter):
        rows = by_iter[it]
        item: Dict[str, float] = {"iter": float(it), "n": float(len(rows))}
        for key in (
            "elite_pred_mean",
            "elite_oracle_mean",
            "elite_invalid_rate",
            "centroid_oracle_pdms",
            "centroid_invalid",
            "centroid_collapse_gap",
            "elite_dispersion_m",
            "elite_native_dist_m",
            "pred_minus_oracle_z",
        ):
            vals = [float(r[key]) for r in rows if key in r and r[key] is not None and math.isfinite(float(r[key]))]
            item[key] = float(np.mean(vals)) if vals else float("nan")
        summary.append(item)
    return summary


def compute_scene_decision_entropy(
    orig_scores: np.ndarray,
    trajectories: np.ndarray,
    method_scores: Optional[np.ndarray] = None,
    top_k: int = 8,
    temperature: float = 0.5,
) -> Dict[str, float]:
    """Compute composite decision entropy to gate high-uncertainty branching points.

    Combines three complementary uncertainty signals (avoiding combinatorial blowup):
      1. `score_entropy`: Shannon entropy of `softmax(z(orig_scores) / temperature)`.
      2. `spatial_mode_entropy`: Mean pairwise path L2 dispersion (meters) among top-K
         trajectories (high when the top candidates represent conflicting maneuvers).
      3. `disagreement_jsd`: Jensen-Shannon divergence between `softmax(z(orig_scores))`
         and `softmax(z(method_scores))` when `method_scores` is provided.
      4. `composite_entropy`: Weighted combination for selecting high-entropy branch frames.
    """
    s0 = np.asarray(orig_scores, dtype=np.float64)
    z0 = _zscore(s0)
    p0 = np.exp(np.clip((z0 - z0.max()) / max(temperature, 1e-4), -40.0, 0.0))
    p0 = p0 / max(float(p0.sum()), 1e-12)
    h_score = float(-np.sum(p0 * np.log(np.clip(p0, 1e-12, 1.0))))
    h_score_norm = h_score / max(math.log(len(s0)), 1e-6)

    k = min(top_k, len(s0))
    top_idx = np.argsort(-s0, kind="mergesort")[:k]
    xy = np.asarray(trajectories[top_idx, :, :2], dtype=np.float64)
    if len(xy) >= 2:
        diff = xy[:, None, :, :] - xy[None, :, :, :]
        pair_l2 = np.linalg.norm(diff, axis=-1).mean(axis=-1)
        iu = np.triu_indices(len(xy), 1)
        spatial_disp = float(pair_l2[iu].mean())
        lat_spread = float(np.ptp(xy[:, -1, 1]))
    else:
        spatial_disp, lat_spread = 0.0, 0.0

    jsd = 0.0
    if method_scores is not None:
        s1 = np.asarray(method_scores, dtype=np.float64)
        z1 = _zscore(s1)
        p1 = np.exp(np.clip((z1 - z1.max()) / max(temperature, 1e-4), -40.0, 0.0))
        p1 = p1 / max(float(p1.sum()), 1e-12)
        m = 0.5 * (p0 + p1)
        kl0 = float(np.sum(p0 * np.log(np.clip(p0, 1e-12, 1.0) / np.clip(m, 1e-12, 1.0))))
        kl1 = float(np.sum(p1 * np.log(np.clip(p1, 1e-12, 1.0) / np.clip(m, 1e-12, 1.0))))
        jsd = 0.5 * (kl0 + kl1)

    # Composite branching priority score (scale-balanced)
    composite = 0.40 * h_score_norm + 0.35 * min(spatial_disp / 3.0, 2.0) + 0.25 * min(jsd / 0.3, 2.0)
    return {
        "score_entropy": h_score,
        "score_entropy_norm": h_score_norm,
        "spatial_dispersion_m": spatial_disp,
        "lateral_spread_m": lat_spread,
        "disagreement_jsd": jsd,
        "composite_entropy": float(composite),
    }


def compute_long_term_rollout_metrics(
    branch_scores: np.ndarray,
    branch_long_term_pdms: np.ndarray,
    branch_long_term_valid: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Long-Term Pairwise Ranking & Long-Term Top-1 Regret over rollout branches.

    Evaluates whether scorer ordering at frame `t` agrees with cumulative / discounted
    multi-step rollout PDMS across future steps `t, t+1, ..., t+H` (as opposed to
    myopic single-step fixed-bank ranking).
    """
    s = np.asarray(branch_scores, dtype=np.float64)
    y_lt = np.asarray(branch_long_term_pdms, dtype=np.float64)
    mask = np.isfinite(s) & np.isfinite(y_lt)
    s, y_lt = s[mask], y_lt[mask]
    n = len(s)
    if n < 2:
        return {
            "long_term_pairwise_ranking": float("nan"),
            "long_term_top1_regret": float("nan"),
            "long_term_selected_pdms": float("nan"),
            "long_term_survival_rate": float("nan"),
            "branch_inversion_rate": float("nan"),
        }

    ii, jj = np.triu_indices(n, 1)
    dy = y_lt[ii] - y_lt[jj]
    ds = s[ii] - s[jj]
    ok = np.abs(dy) > 1e-4
    if ok.any():
        agree = np.where(np.abs(ds[ok]) <= 1e-8, 0.5, (ds[ok] * dy[ok] > 0).astype(float))
        lt_pair = float(agree.mean())
        inv_rate = float((ds[ok] * dy[ok] < 0).mean())
    else:
        lt_pair, inv_rate = float("nan"), float("nan")

    top_idx = int(np.argmax(s))
    sel_pdms = float(y_lt[top_idx])
    best_pdms = float(y_lt.max())
    regret = float(best_pdms - sel_pdms)
    surv = float(np.asarray(branch_long_term_valid)[mask][top_idx]) if branch_long_term_valid is not None else float("nan")
    return {
        "long_term_pairwise_ranking": lt_pair,
        "long_term_top1_regret": regret,
        "long_term_selected_pdms": sel_pdms,
        "long_term_survival_rate": surv,
        "branch_inversion_rate": inv_rate,
    }


def evaluate_cross_model_metric_alignment(
    model_records: Sequence[Dict[str, Any]],
    e2e_key: str = "e2e_pdms",
    e2e_invalid_key: str = "e2e_invalid_pct",
) -> List[Dict[str, Any]]:
    """Gold-standard test of metric alignment: Cross-Model Ranking & Selection Regret.

    Given `M` evaluated `(Algorithm A, alpha)` candidates where each record has:
      - `name`: candidate identifier
      - `e2e_pdms`: true E2E CEM PDMS (x100)
      - `e2e_invalid_pct`: true E2E invalid rate (%)
      - `proxy_metrics`: dict of candidate proxy metrics (legacy + CEM-aligned + long-term)

    For EVERY proxy metric `m`, computes:
      1. `cross_model_spearman`: Spearman correlation between metric `m` and true E2E PDMS
         across all `M` candidate models.
      2. `cross_model_pearson`: Pearson correlation across all `M` candidates.
      3. `selected_model`: which model metric `m` would pick as #1.
      4. `selection_regret_e2e_pdms`: `best_true_e2e_pdms - e2e_pdms(selected_model)` (0 = optimal!).
      5. `top3_overlap`: fraction of metric `m`'s top-3 models that are in the true E2E top-3.
      6. `goodhart_inversion`: True if picking by metric `m` loses >= 0.15 E2E PDMS vs oracle best
         or picks a worse-than-baseline model while claiming positive metric gain.
    """
    if len(model_records) < 3:
        return []
    e2e_vals = np.array([float(r[e2e_key]) for r in model_records], dtype=np.float64)
    best_e2e = float(np.nanmax(e2e_vals))
    true_top3 = set(np.argsort(-e2e_vals)[: min(3, len(e2e_vals))].tolist())

    metric_names = sorted({k for r in model_records for k in r.get("proxy_metrics", {}) if k in METRIC_DIRECTIONS})
    rows: List[Dict[str, Any]] = []
    for m_name in metric_names:
        direction = METRIC_DIRECTIONS[m_name]
        raw = np.array([float(r.get("proxy_metrics", {}).get(m_name, float("nan"))) for r in model_records])
        aligned = raw * direction
        valid = np.isfinite(aligned) & np.isfinite(e2e_vals)
        if valid.sum() < 3:
            continue

        valid_idx = np.flatnonzero(valid)
        best_local = int(np.argmax(aligned[valid_idx]))
        picked_idx = int(valid_idx[best_local])
        picked_rec = model_records[picked_idx]
        picked_e2e = float(e2e_vals[picked_idx])
        sel_regret = float(best_e2e - picked_e2e)

        k3 = min(3, len(valid_idx))
        pred_top3 = set(valid_idx[np.argsort(-aligned[valid_idx])[:k3]].tolist())
        top3_overlap = float(len(pred_top3 & true_top3) / k3)

        rho = _safe_spearman(aligned[valid], e2e_vals[valid])
        pear = _safe_pearson(aligned[valid], e2e_vals[valid])
        inv_vals = np.array([float(r.get(e2e_invalid_key, float("nan"))) for r in model_records])
        rho_safe = _safe_spearman(aligned[valid], -inv_vals[valid])

        rows.append(
            {
                "metric": m_name,
                "family": "legacy_bank" if m_name in LEGACY_BANK_METRICS else "cem_aligned",
                "n_models": int(valid.sum()),
                "cross_model_spearman": rho,
                "cross_model_pearson": pear,
                "cross_model_safety_spearman": rho_safe,
                "selected_model": str(picked_rec["name"]),
                "selected_model_e2e_pdms": picked_e2e,
                "selection_regret_e2e_pdms": sel_regret,
                "top3_overlap": top3_overlap,
                "goodhart_inversion": bool(sel_regret >= 0.15 or (np.isfinite(rho) and rho < 0.0)),
            }
        )

    rows.sort(
        key=lambda r: (
            r["selection_regret_e2e_pdms"],
            -(r["cross_model_spearman"] if np.isfinite(r["cross_model_spearman"]) else -9.0),
        )
    )
    return rows

