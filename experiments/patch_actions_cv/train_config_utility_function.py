"""Fit a scoring function f(scene_features, config_a) -> R over the 5^5 configuration space
so that argmax_a f(scene, a) recovers the optimal patch-action configuration.

Supports all 623 supervised train / 194 supervised val scenes (both 5-patch 355/3125 spaces
and 14/15-patch spaces via permutation-invariant action-weighted visual aggregations).
Strictly image-only + action-combination inputs (zero oracle leakage at test time), non-MLP:
  - LightGBM LambdaRank (optimizing NDCG@1/@5 per scene)
  - XGBoost rank:ndcg (LambdaMART per scene)
  - LightGBM Utility Regressor (predicting guarded quality_gain directly)
  - Scene-normalized Ensemble
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import IncrementalPCA
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.features import GRID_COLS, GRID_ROWS, PATCH_SIZE, feature_names
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_CAM = GRID_ROWS * GRID_COLS  # 240
PATCHES_PER_SCENE = 4 * PATCHES_PER_CAM  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"

# Compact, high-signal classical CV subset for action-weighted visual profiles (14 dims)
KEY_CV_COLS = (
    "v_mean", "s_mean", "l_mean",
    "laplacian_var", "sobel_mag_mean", "canny_density",
    "rms_contrast", "gray_entropy", "fft_high_ratio",
    "rel_laplacian_ratio", "rel_sobel_ratio",
    "norm_cx", "norm_cy", "dist_lower_center",
)


def _map_regions_to_flat_indices(regs: np.ndarray, scene_offset: int) -> np.ndarray:
    """Map `(K, 4)` [cam_idx, x0, y0, size] regions to flattened `(N_scenes * 960)` feature indices."""
    gx0 = np.tile(np.arange(GRID_COLS) * PATCH_SIZE, GRID_ROWS)
    gy0 = np.repeat(np.arange(GRID_ROWS) * PATCH_SIZE, GRID_COLS)
    gx1 = gx0 + PATCH_SIZE
    gy1 = gy0 + PATCH_SIZE
    g_area = float(PATCH_SIZE * PATCH_SIZE)

    idxs = np.empty(len(regs), dtype=np.int64)
    for k, (cam_idx, x0, y0, size) in enumerate(regs):
        x1, y1 = int(x0 + size), int(y0 + size)
        ix0, iy0 = np.maximum(gx0, int(x0)), np.maximum(gy0, int(y0))
        ix1, iy1 = np.minimum(gx1, x1), np.minimum(gy1, y1)
        frac = (np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)) / g_area
        best_g = int(np.argmax(frac))
        idxs[k] = scene_offset + int(cam_idx) * PATCHES_PER_CAM + best_g
    return idxs


def build_config_features_for_scene(
    amounts: np.ndarray,
    patch_vis: np.ndarray,
    patch_cam: np.ndarray,
) -> np.ndarray:
    """Build `(M_configs, D_feat)` representation of every action combination `a` in a scene.

    Args:
        amounts: `(M, K)` float32 action matrix in `{-1.0, -0.5, 0, +0.5, +1.0}`.
        patch_vis: `(K, F)` float32 visual features (CV + DINOv2 saliency + DINOv2 PCA) of the K patches.
        patch_cam: `(K,)` int64 camera index in `0..3` for each patch.
    """
    m, k = amounts.shape
    eps = 1e-6

    abs_a = np.abs(amounts)
    blur_w = np.maximum(0.0, -amounts)  # (M, K)
    sharp_w = np.maximum(0.0, amounts)  # (M, K)

    # 1. Global action-combination statistics (16 dims)
    n_active = (abs_a > 1e-6).sum(axis=1, keepdims=True).astype(np.float32)
    n_blur = (amounts < -1e-6).sum(axis=1, keepdims=True).astype(np.float32)
    n_sharp = (amounts > 1e-6).sum(axis=1, keepdims=True).astype(np.float32)
    n_blur2 = (amounts <= -0.75).sum(axis=1, keepdims=True).astype(np.float32)
    n_blur1 = ((amounts < -1e-6) & (amounts > -0.75)).sum(axis=1, keepdims=True).astype(np.float32)
    n_sharp1 = ((amounts > 1e-6) & (amounts < 0.75)).sum(axis=1, keepdims=True).astype(np.float32)
    n_sharp2 = (amounts >= 0.75).sum(axis=1, keepdims=True).astype(np.float32)

    sum_abs = abs_a.sum(axis=1, keepdims=True)
    sum_signed = amounts.sum(axis=1, keepdims=True)
    sum_blur = blur_w.sum(axis=1, keepdims=True)
    sum_sharp = sharp_w.sum(axis=1, keepdims=True)
    is_identity = (n_active == 0).astype(np.float32)
    frac_active = n_active / float(k)
    blur_ratio = sum_blur / (sum_abs + eps)
    polarity = np.abs(sum_signed) / (sum_abs + eps)
    std_a = amounts.std(axis=1, keepdims=True)

    # Per-camera blur & sharpen intensity (8 dims)
    cam_blur = np.zeros((m, 4), dtype=np.float32)
    cam_sharp = np.zeros((m, 4), dtype=np.float32)
    for c in range(4):
        cm = patch_cam == c
        if cm.any():
            cam_blur[:, c] = blur_w[:, cm].sum(axis=1)
            cam_sharp[:, c] = sharp_w[:, cm].sum(axis=1)

    # 2. First-5 slot direct actions + pairwise products (padded if K != 5; exact for 5^5 scenes) (20 dims)
    a5 = np.zeros((m, 5), dtype=np.float32)
    k5 = min(5, k)
    a5[:, :k5] = amounts[:, :k5]
    abs_a5 = np.abs(a5)
    pairs = np.stack([a5[:, i] * a5[:, j] for i in range(5) for j in range(i + 1, 5)], axis=1)  # (M, 10)

    # 3. Visual x Action Coupling (permutation-invariant!)
    # Weighted mean visual vector of blurred patches, sharpened patches, net signed, and contrast
    vis_blur = (blur_w @ patch_vis) / (sum_blur + eps)          # (M, F)
    vis_sharp = (sharp_w @ patch_vis) / (sum_sharp + eps)       # (M, F)
    vis_signed = (amounts @ patch_vis) / float(k)               # (M, F)
    vis_diff = vis_sharp - vis_blur                             # (M, F)
    vis_scene_mean = np.broadcast_to(patch_vis.mean(axis=0, keepdims=True), (m, patch_vis.shape[1]))

    return np.concatenate(
        [
            n_active, n_blur, n_sharp, n_blur2, n_blur1, n_sharp1, n_sharp2,
            sum_abs, sum_signed, sum_blur, sum_sharp, is_identity, frac_active,
            blur_ratio, polarity, std_a,
            cam_blur, cam_sharp,
            a5, abs_a5, pairs,
            vis_blur, vis_sharp, vis_signed, vis_diff, vis_scene_mean,
        ],
        axis=1,
    ).astype(np.float32)


def load_split_configs(
    dataset_root: Path,
    split: str,
    patch_vis_all: np.ndarray,
    max_configs_per_train_scene: int | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
    """Build `(X, y_utility, y_rank_grade, scene_meta)` across all supervised scenes in `split`."""
    rows = [
        json.loads(line)
        for line in (dataset_root / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r.get("quality_supervision_mask")]

    rng = np.random.default_rng(seed)
    x_list, y_util_list, y_grade_list = [], [], []
    scene_meta: List[dict] = []

    offset_rows = 0
    for s_idx, row in enumerate(rows):
        z = np.load(dataset_root / row["configurations"])
        regs = z["regions"]
        amounts = z["amounts"].astype(np.float32)
        quality = z["quality"].astype(np.float64)
        guard = z["oracle_guard"].astype(bool)
        id_i = int(z["identity_index"])
        best_i = int(z["best_index"])

        n_cfg = len(amounts)
        q_gain = (quality - quality[id_i]) * 100.0  # percentage points

        # For huge 15-patch train scenes (9k-52k rows), subsample while keeping best + top + identity
        if max_configs_per_train_scene is not None and n_cfg > max_configs_per_train_scene:
            top_keep = np.argsort(-np.where(guard, q_gain, -1e9))[:100]
            must = np.unique(np.concatenate([[id_i, best_i], top_keep]))
            rem = np.setdiff1d(np.arange(n_cfg), must)
            extra = rng.choice(rem, size=max(0, max_configs_per_train_scene - len(must)), replace=False)
            take = np.sort(np.concatenate([must, extra]))
            amounts = amounts[take]
            q_gain = q_gain[take]
            guard = guard[take]
            id_i = int(np.where(take == id_i)[0][0])
            best_i = int(np.where(take == best_i)[0][0])
            n_cfg = len(amounts)

        flat_idxs = _map_regions_to_flat_indices(regs, scene_offset=s_idx * PATCHES_PER_SCENE)
        p_vis = patch_vis_all[flat_idxs]
        p_cam = regs[:, 0].astype(np.int64)

        x_sc = build_config_features_for_scene(amounts, p_vis, p_cam)

        # Guarded utility target (penalize guard-violating configs so f learns safe maxima)
        y_util = np.where(guard, q_gain, q_gain - 5.0).astype(np.float32)

        # Discrete relevance grade 0..4 for LambdaMART / LambdaRank (4 = best/near-optimal!)
        best_q = q_gain[best_i]
        near_opt = guard & (q_gain >= best_q - 0.5)
        grade = np.zeros(n_cfg, dtype=np.int32)
        grade[guard & (q_gain > 0.0)] = 1
        grade[guard & (q_gain >= 0.5 * max(0.5, best_q))] = 2
        grade[near_opt] = 3
        grade[best_i] = 4

        x_list.append(x_sc)
        y_util_list.append(y_util)
        y_grade_list.append(grade)
        scene_meta.append({
            "token": row["token"],
            "n_patches": int(len(regs)),
            "start": offset_rows,
            "end": offset_rows + n_cfg,
            "n_configs": n_cfg,
            "identity_idx": id_i,
            "best_idx": best_i,
            "q_gain": q_gain,
            "guard": guard,
            "near_opt": near_opt,
        })
        offset_rows += n_cfg

    return (
        np.concatenate(x_list, axis=0),
        np.concatenate(y_util_list, axis=0),
        np.concatenate(y_grade_list, axis=0),
        scene_meta,
    )


def evaluate_selector(scores: np.ndarray, scene_meta: List[dict], subset_5patch_only: bool = False) -> dict:
    """Evaluate argmax_a f(scene, a) on validation scenes against real quality_gain & optimal labels."""
    gains_top1, gains_best5, oracle_gains = [], [], []
    near_opt_hit1, near_opt_hit5 = 0, 0
    exact_hit1, exact_hit5 = 0, 0
    guard_ok1, positive_gain1 = 0, 0
    spearmans, ranks_of_best = [], []

    selected = [m for m in scene_meta if (not subset_5patch_only or m["n_patches"] == 5)]
    for m in selected:
        sc = scores[m["start"] : m["end"]]
        qg = m["q_gain"]
        gd = m["guard"]
        no = m["near_opt"]
        bi = m["best_idx"]

        order = np.argsort(-sc)
        top1 = int(order[0])
        top5 = order[:5]

        gains_top1.append(float(qg[top1]))
        gains_best5.append(float(np.max(qg[top5])))
        oracle_gains.append(float(qg[bi]))

        if no[top1]:
            near_opt_hit1 += 1
        if bool(no[top5].any()):
            near_opt_hit5 += 1
        if top1 == bi:
            exact_hit1 += 1
        if bi in top5:
            exact_hit5 += 1
        if gd[top1]:
            guard_ok1 += 1
        if qg[top1] > 0.0:
            positive_gain1 += 1

        rho = spearmanr(sc, qg).statistic
        if np.isfinite(rho):
            spearmans.append(float(rho))
        best_rank = int(np.where(order == bi)[0][0]) + 1
        ranks_of_best.append(best_rank / float(m["n_configs"]))

    n = len(selected)
    mean_top1 = float(np.mean(gains_top1))
    mean_ora = float(np.mean(oracle_gains))
    return {
        "n_scenes": n,
        "mean_quality_gain_top1_pp": mean_top1,
        "median_quality_gain_top1_pp": float(np.median(gains_top1)),
        "mean_best_of_top5_gain_pp": float(np.mean(gains_best5)),
        "oracle_upper_bound_pp": mean_ora,
        "oracle_capture_ratio": mean_top1 / max(1e-6, mean_ora),
        "positive_gain_scene_rate": positive_gain1 / float(n),
        "guard_pass_rate": guard_ok1 / float(n),
        "near_optimal_hit_at_1": near_opt_hit1 / float(n),
        "near_optimal_hit_at_5": near_opt_hit5 / float(n),
        "exact_best_at_1": exact_hit1 / float(n),
        "exact_best_at_5": exact_hit5 / float(n),
        "mean_spearman": float(np.mean(spearmans)) if spearmans else float("nan"),
        "mean_best_rank_percentile": float(np.mean(ranks_of_best)),
    }


def _scene_zscore_varlen(scores: np.ndarray, scene_meta: List[dict]) -> np.ndarray:
    out = np.empty_like(scores, dtype=np.float64)
    for m in scene_meta:
        s = scores[m["start"] : m["end"]]
        out[m["start"] : m["end"]] = (s - s.mean()) / (s.std() + 1e-6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, x_va_base = d["x_train"], d["x_val"]
    with np.load(args.output_dir / "dinov2_patch_embeddings_cache.npz") as d:
        emb_tr, sal_tr, emb_va, sal_va = d["emb_train"], d["sal_train"], d["emb_val"], d["sal_val"]

    # Build compact 36-dim visual descriptor per patch (14 key CV + 6 DINOv2 saliency + 16 DINOv2 PCA)
    fnames = feature_names()
    cv_idx = [fnames.index(c) for c in KEY_CV_COLS]
    ipca = IncrementalPCA(n_components=16)
    for s in range(0, len(emb_tr), 50_000):
        ipca.partial_fit(emb_tr[s : s + 50_000].astype(np.float32))
    tr_p16 = np.concatenate([ipca.transform(emb_tr[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_tr), 50_000)])
    va_p16 = np.concatenate([ipca.transform(emb_va[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_va), 50_000)])

    tr_vis = np.concatenate([x_tr_base[:, cv_idx], sal_tr, tr_p16], axis=1).astype(np.float32)
    va_vis = np.concatenate([x_va_base[:, cv_idx], sal_va, va_p16], axis=1).astype(np.float32)

    print("Building configuration-level datasets (train capped at 1000/scene for 15-patch scenes; val full)...", flush=True)
    x_tr, y_tr_util, y_tr_grade, tr_meta = load_split_configs(
        args.dataset_dir, "train", tr_vis, max_configs_per_train_scene=1000, seed=args.seed
    )
    x_va, y_va_util, y_va_grade, va_meta = load_split_configs(
        args.dataset_dir, "val", va_vis, max_configs_per_train_scene=None, seed=args.seed
    )
    tr_groups = [m["n_configs"] for m in tr_meta]
    print(f"Config matrices: train={x_tr.shape} ({len(tr_meta)} scenes), val={x_va.shape} ({len(va_meta)} scenes)", flush=True)

    # Random baseline on val
    rng = np.random.default_rng(args.seed)
    rand_scores = rng.standard_normal(len(x_va))
    res_random = evaluate_selector(rand_scores, va_meta, subset_5patch_only=False)
    res_random_5 = evaluate_selector(rand_scores, va_meta, subset_5patch_only=True)

    # 1. LightGBM LambdaRank (f: config -> R maximizing NDCG@1/@5)
    print("\nTraining f_1: LightGBM LambdaRank...", flush=True)
    t1 = time.monotonic()
    m_lgb_rank = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[1, 5],
        n_estimators=500,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        min_child_samples=40,
        reg_lambda=10.0,
        n_jobs=-1,
        random_state=args.seed,
        verbosity=-1,
    )
    m_lgb_rank.fit(x_tr, y_tr_grade, group=tr_groups)
    s_lgb_rank = m_lgb_rank.predict(x_va)
    print(f"  Done ({time.monotonic() - t1:.1f}s)", flush=True)

    # 2. XGBoost rank:ndcg (LambdaMART)
    print("Training f_2: XGBoost rank:ndcg...", flush=True)
    t1 = time.monotonic()
    m_xgb_rank = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@5",
        tree_method="hist",
        n_estimators=500,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_weight=30,
        reg_lambda=10.0,
        n_jobs=-1,
        random_state=args.seed,
    )
    m_xgb_rank.fit(x_tr, y_tr_grade, group=tr_groups, verbose=False)
    s_xgb_rank = m_xgb_rank.predict(x_va)
    print(f"  Done ({time.monotonic() - t1:.1f}s)", flush=True)

    # 3. LightGBM Direct Utility Regressor (predicts guarded quality_gain directly)
    print("Training f_3: LightGBM Utility Regressor...", flush=True)
    t1 = time.monotonic()
    m_lgb_reg = lgb.LGBMRegressor(
        objective="huber",
        n_estimators=500,
        num_leaves=31,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.5,
        min_child_samples=40,
        reg_lambda=10.0,
        n_jobs=-1,
        random_state=args.seed,
        verbosity=-1,
    )
    m_lgb_reg.fit(x_tr, y_tr_util)
    s_lgb_reg = m_lgb_reg.predict(x_va)
    print(f"  Done ({time.monotonic() - t1:.1f}s)", flush=True)

    # 4. Scene-normalized Ensemble f_ens(a)
    s_ens = (
        _scene_zscore_varlen(s_lgb_rank, va_meta)
        + _scene_zscore_varlen(s_xgb_rank, va_meta)
        + _scene_zscore_varlen(s_lgb_reg, va_meta)
    ) / 3.0

    results_all: Dict[str, dict] = {"random_baseline": res_random}
    results_5p: Dict[str, dict] = {"random_baseline": res_random_5}

    print("\n=== Validation Results: argmax_a f(scene, a) across ALL 194 Val Scenes ===", flush=True)
    for name, sc in [
        ("random_baseline", rand_scores),
        ("lgb_lambdarank", s_lgb_rank),
        ("xgb_rank_ndcg", s_xgb_rank),
        ("lgb_utility_reg", s_lgb_reg),
        ("ensemble_f", s_ens),
    ]:
        if name != "random_baseline":
            results_all[name] = evaluate_selector(sc, va_meta, subset_5patch_only=False)
            results_5p[name] = evaluate_selector(sc, va_meta, subset_5patch_only=True)
        m = results_all[name]
        print(
            f"  [{name:16s}] Top1_gain={m['mean_quality_gain_top1_pp']:+.3f}pp "
            f"(Best5={m['mean_best_of_top5_gain_pp']:+.3f}pp / Oracle={m['oracle_upper_bound_pp']:+.3f}pp) | "
            f"PosRate={m['positive_gain_scene_rate']:.3f} GuardOK={m['guard_pass_rate']:.3f} | "
            f"NearOpt@1={m['near_optimal_hit_at_1']:.3f} NearOpt@5={m['near_optimal_hit_at_5']:.3f} | "
            f"Spearman={m['mean_spearman']:+.3f}",
            flush=True,
        )

    print("\n=== Subset: 175 Standard 5-Patch Val Scenes (5^5 space) ===", flush=True)
    for name, m in results_5p.items():
        print(
            f"  [{name:16s}] Top1_gain={m['mean_quality_gain_top1_pp']:+.3f}pp "
            f"(Best5={m['mean_best_of_top5_gain_pp']:+.3f}pp / Oracle={m['oracle_upper_bound_pp']:+.3f}pp) | "
            f"NearOpt@1={m['near_optimal_hit_at_1']:.3f} NearOpt@5={m['near_optimal_hit_at_5']:.3f} | "
            f"Spearman={m['mean_spearman']:+.3f}",
            flush=True,
        )

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"lgb_rank": m_lgb_rank, "xgb_rank": m_xgb_rank, "lgb_reg": m_lgb_reg, "ipca16": ipca},
        models_dir / "config_utility_f.joblib",
    )

    out = {
        "n_config_features": int(x_tr.shape[1]),
        "all_194_val_scenes": results_all,
        "standard_175_5patch_val_scenes": results_5p,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    dump_json(args.output_dir / "metrics_config_utility_f.json", out)
    print(f"\nSaved -> {args.output_dir / 'metrics_config_utility_f.json'}", flush=True)


if __name__ == "__main__":
    main()
