"""Level-1 + Level-2 Spatial Stacking non-MLP pipeline to boost blur F1 and sharpen F1.

Combines:
1. Rich classical CV descriptors (50 base + 20 Gabor/Harris/DoG/HSV-semantic + spatial context = 140+ dims)
2. Level-1 5-fold scene-grouped OOF direct 3-class + binary active GBDT ensembles on all 598k train patches
3. Level-2 Spatial & Scene-Relative Stacking GBDT (exploiting the 71% 3x3 spatial clustering of active
   patches and per-scene top-K ranking)
4. Leak-free OOF optimization of per-class decision multipliers `(w_keep, w_blur, w_sharpen)` for Macro-F1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, uniform_filter
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.context_features import add_spatial_context_features
from src.cv_algorithms.features import CAMERAS, GRID_COLS, GRID_ROWS, IMAGE_HEIGHT, IMAGE_WIDTH, PATCH_SIZE
from src.cv_algorithms.rich_features import extract_rich_camera_grid_features
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_SCENE = 4 * GRID_ROWS * GRID_COLS  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def extract_or_load_rich_features(dataset_root: Path, output_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Extract and cache the 20-dim Gabor/Harris/DoG/HSV-semantic features for train and val."""
    rich_cache = output_dir / "rich_cv_features_cache.npz"
    if rich_cache.exists():
        print(f"Loading cached rich CV features from {rich_cache}", flush=True)
        with np.load(rich_cache) as d:
            return d["x_train_rich"], d["x_val_rich"]

    if (dataset_root / "manifests" / "train.jsonl").exists():
        base_dir = dataset_root
    else:
        version = (dataset_root / "CURRENT").read_text().strip()
        base_dir = dataset_root / "releases" / version

    def _run_split(split: str) -> np.ndarray:
        rows = [
            json.loads(line)
            for line in (base_dir / "manifests" / f"{split}.jsonl").read_text().splitlines()
        ]
        rows = [r for r in rows if r.get("quality_supervision_mask")]
        feats_list: List[np.ndarray] = []
        t0 = time.monotonic()
        for idx, row in enumerate(rows):
            for cam_name in CAMERAS:
                img_path = dataset_root / row["images"][cam_name]["path"]
                with Image.open(img_path) as im:
                    rgb = np.asarray(im.convert("RGB").resize((IMAGE_WIDTH, IMAGE_HEIGHT)), dtype=np.uint8)
                feats_list.append(extract_rich_camera_grid_features(rgb, patch_size=PATCH_SIZE))
            if (idx + 1) % 200 == 0 or (idx + 1) == len(rows):
                print(f"[rich {split}] {idx + 1}/{len(rows)} scenes ({time.monotonic()-t0:.1f}s)", flush=True)
        return np.concatenate(feats_list, axis=0)

    x_tr_rich = _run_split("train")
    x_va_rich = _run_split("val")
    np.savez_compressed(rich_cache, x_train_rich=x_tr_rich, x_val_rich=x_va_rich)
    return x_tr_rich, x_va_rich


def build_level2_spatial_meta_features(
    p3: np.ndarray,
    p_act: np.ndarray,
    x_base_and_rich: np.ndarray,
) -> np.ndarray:
    """Build Level-2 spatial stacking features from Level-1 3-class & active probability maps.

    Captures:
    - 3x3 and 5x5 neighborhood mean, max, and center-minus-mean of P(active), P(blur), P(sharpen)
    - 4-connected neighbor probabilities (up, down, left, right)
    - Scene-relative probability ratios and within-scene ranks (adaptive per-scene thresholding)
    - Key geometric & visual cues (camera, grid row/col, corner density, sharpness)
    """
    n_scenes = len(p3) // PATCHES_PER_SCENE
    # Stack [p_act, p_blur, p_sharpen] -> (S, 4, 12, 20, 3)
    pmap = np.stack([p_act, p3[:, 1], p3[:, 2]], axis=-1).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 3)

    eps = 1e-6
    log_odds_act = np.log(np.clip(pmap[..., 0:1], eps, 1.0 - eps) / np.clip(1.0 - pmap[..., 0:1], eps, 1.0))
    dir_ratio = pmap[..., 2:3] / (pmap[..., 1:2] + pmap[..., 2:3] + eps)

    # 3x3 and 5x5 spatial neighborhood aggregations
    mean3 = uniform_filter(pmap, size=(1, 1, 3, 3, 1), mode="constant")
    max3 = maximum_filter(pmap, size=(1, 1, 3, 3, 1), mode="constant")
    mean5 = uniform_filter(pmap, size=(1, 1, 5, 5, 1), mode="constant")
    max5 = maximum_filter(pmap, size=(1, 1, 5, 5, 1), mode="constant")
    diff3 = pmap - mean3

    # 4-connected neighbors of p_active
    pa = pmap[..., 0]
    up = np.pad(pa[:, :, :-1, :], ((0, 0), (0, 0), (1, 0), (0, 0)))
    dn = np.pad(pa[:, :, 1:, :], ((0, 0), (0, 0), (0, 1), (0, 0)))
    lt = np.pad(pa[:, :, :, :-1], ((0, 0), (0, 0), (0, 0), (1, 0)))
    rt = np.pad(pa[:, :, :, 1:], ((0, 0), (0, 0), (0, 0), (0, 1)))
    nbr4 = np.stack([up, dn, lt, rt], axis=-1)
    nbr4_max = nbr4.max(axis=-1, keepdims=True)
    nbr4_mean = nbr4.mean(axis=-1, keepdims=True)

    # Scene-relative normalization & within-scene rank
    pa_scene = pa.reshape(n_scenes, PATCHES_PER_SCENE)
    scene_max = pa_scene.max(axis=1, keepdims=True) + eps
    scene_sum = pa_scene.sum(axis=1, keepdims=True) + eps
    top5_mean = np.partition(pa_scene, -5, axis=1)[:, -5:].mean(axis=1, keepdims=True) + eps

    rel_scene_max = (pa_scene / scene_max).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    rel_top5 = (pa_scene / top5_mean).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    scene_exp_cnt = np.broadcast_to(
        scene_sum.reshape(n_scenes, 1, 1, 1, 1), (n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    )

    # Descending rank within scene (0 = highest probability patch in scene)
    order = np.argsort(-pa_scene, axis=1)
    ranks = np.empty_like(pa_scene, dtype=np.float32)
    s_idx = np.arange(n_scenes)[:, None]
    ranks[s_idx, order] = np.arange(PATCHES_PER_SCENE, dtype=np.float32)[None, :]
    norm_rank = (ranks / float(PATCHES_PER_SCENE)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    inv_rank = (1.0 / (ranks + 1.0)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)

    # Same for p_blur and p_sharpen relative to scene max
    pb_scene = pmap[..., 1].reshape(n_scenes, PATCHES_PER_SCENE)
    ps_scene = pmap[..., 2].reshape(n_scenes, PATCHES_PER_SCENE)
    rel_pb = (pb_scene / (pb_scene.max(axis=1, keepdims=True) + eps)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    rel_ps = (ps_scene / (ps_scene.max(axis=1, keepdims=True) + eps)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)

    # Select compact geometric + key visual cues from base+rich features
    # Base indices: 43..49 (cam_onehot, norm_cx, norm_cy, dist_lower_center), 18 (lap_var), 20 (sobel), 39..42 (rel_*)
    # Rich starts at 50: 50 (corner_mean), 52 (corner_density), 68 (grid_row), 69 (grid_col)
    keep_cols = [18, 20, 24, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 68, 69]
    extra_cv = x_base_and_rich[:, keep_cols].reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, len(keep_cols))

    meta = np.concatenate(
        [
            pmap,
            log_odds_act,
            dir_ratio,
            mean3,
            max3,
            mean5,
            max5,
            diff3,
            nbr4,
            nbr4_max,
            nbr4_mean,
            rel_scene_max,
            rel_top5,
            scene_exp_cnt,
            norm_rank,
            inv_rank,
            rel_pb,
            rel_ps,
            extra_cv,
        ],
        axis=-1,
    ).astype(np.float32)
    return meta.reshape(len(p3), -1)


def optimize_class_multipliers_oof(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, float]:
    """Optimize `(w_blur, w_sharpen)` multipliers on `probs * [1, w_blur, w_sharpen]` for Macro-F1."""
    best = {"macro_f1": -1.0, "blur_f1": 0.0, "sharpen_f1": 0.0, "w_blur": 1.0, "w_sharpen": 1.0}

    # Coarse log-spaced grid
    coarse = np.geomspace(1.0, 25.0, 25)
    for wb in coarse:
        for ws in coarse:
            scaled = oof_probs * np.array([1.0, wb, ws], dtype=np.float64)
            preds = scaled.argmax(axis=1)
            f1s = f1_score(y_true, preds, average=None, labels=[0, 1, 2], zero_division=0)
            mf1 = float(f1s.mean())
            if mf1 > best["macro_f1"]:
                best = {
                    "macro_f1": mf1,
                    "blur_f1": float(f1s[1]),
                    "sharpen_f1": float(f1s[2]),
                    "w_blur": float(wb),
                    "w_sharpen": float(ws),
                }

    # Fine refinement around best
    wb0, ws0 = best["w_blur"], best["w_sharpen"]
    for wb in np.linspace(max(0.5, wb0 * 0.7), wb0 * 1.3, 15):
        for ws in np.linspace(max(0.5, ws0 * 0.7), ws0 * 1.3, 15):
            scaled = oof_probs * np.array([1.0, wb, ws], dtype=np.float64)
            preds = scaled.argmax(axis=1)
            f1s = f1_score(y_true, preds, average=None, labels=[0, 1, 2], zero_division=0)
            mf1 = float(f1s.mean())
            if mf1 > best["macro_f1"]:
                best = {
                    "macro_f1": mf1,
                    "blur_f1": float(f1s[1]),
                    "sharpen_f1": float(f1s[2]),
                    "w_blur": float(wb),
                    "w_sharpen": float(ws),
                }
    return best


def eval_predictions(y_true: np.ndarray, probs: np.ndarray, w_blur: float, w_sharpen: float) -> dict:
    scaled = probs * np.array([1.0, w_blur, w_sharpen], dtype=np.float64)
    preds = scaled.argmax(axis=1)
    p_act = 1.0 - probs[:, 0]
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "active_roc_auc": float(roc_auc_score((y_true > 0).astype(int), p_act)),
        "active_pr_auc": float(average_precision_score((y_true > 0).astype(int), p_act)),
        "blur_pr_auc": float(average_precision_score((y_true == 1).astype(int), probs[:, 1])),
        "sharpen_pr_auc": float(average_precision_score((y_true == 2).astype(int), probs[:, 2])),
        "per_class": classification_report(
            y_true, preds, target_names=["keep", "blur", "sharpen"], output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.monotonic()
    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, y_train = d["x_train"], d["y_train"]
        x_va_base, y_val = d["x_val"], d["y_val"]

    x_tr_rich, x_va_rich = extract_or_load_rich_features(args.dataset_dir, args.output_dir)

    print("Building 140-dim rich + spatial-context CV feature matrix...", flush=True)
    x_tr_ctx = add_spatial_context_features(x_tr_base)
    x_va_ctx = add_spatial_context_features(x_va_base)
    x_train = np.concatenate([x_tr_ctx, x_tr_rich], axis=1).astype(np.float32)
    x_val = np.concatenate([x_va_ctx, x_va_rich], axis=1).astype(np.float32)
    x_tr_br = np.concatenate([x_tr_base, x_tr_rich], axis=1).astype(np.float32)
    x_va_br = np.concatenate([x_va_base, x_va_rich], axis=1).astype(np.float32)
    print(f"Feature shapes: train={x_train.shape}, val={x_val.shape}", flush=True)

    n_train_scenes = len(y_train) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)
    y_tr_act = (y_train > 0).astype(np.int64)

    # Level-1: 5-fold scene-grouped OOF (direct 3-class + binary active detector)
    print(f"\n=== Level 1: {args.folds}-Fold Scene-Grouped OOF on 598,080 train patches ===", flush=True)
    gkf = GroupKFold(n_splits=args.folds)
    oof_p3 = np.zeros((len(y_train), 3), dtype=np.float64)
    oof_pa = np.zeros(len(y_train), dtype=np.float64)
    val_p3_folds = []
    val_pa_folds = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_train, y_train, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        # Direct 3-class HGB (learns keep/blur/sharpen jointly on all 598k patches!)
        m3 = HistGradientBoostingClassifier(
            max_iter=350, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + fold,
        )
        m3.fit(x_train[tr_idx], y_train[tr_idx])
        oof_p3[va_idx] = m3.predict_proba(x_train[va_idx])
        val_p3_folds.append(m3.predict_proba(x_val))

        # Dedicated binary active-vs-keep HGB
        ma = HistGradientBoostingClassifier(
            max_iter=350, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + 100 + fold,
        )
        ma.fit(x_train[tr_idx], y_tr_act[tr_idx])
        oof_pa[va_idx] = ma.predict_proba(x_train[va_idx])[:, 1]
        val_pa_folds.append(ma.predict_proba(x_val)[:, 1])

        ap_a = average_precision_score(y_tr_act[va_idx], oof_pa[va_idx])
        ap_b = average_precision_score((y_train[va_idx] == 1).astype(int), oof_p3[va_idx, 1])
        ap_s = average_precision_score((y_train[va_idx] == 2).astype(int), oof_p3[va_idx, 2])
        print(
            f"  Fold {fold}/{args.folds}: act_PR={ap_a:.4f} blur_PR={ap_b:.4f} sharp_PR={ap_s:.4f} "
            f"({time.monotonic()-f_t0:.1f}s)",
            flush=True,
        )

    val_p3_l1 = np.mean(val_p3_folds, axis=0)
    val_pa_l1 = np.mean(val_pa_folds, axis=0)

    # Evaluate Level-1 directly before spatial stacking
    l1_mult = optimize_class_multipliers_oof(oof_p3, y_train)
    l1_val_metrics = eval_predictions(y_val, val_p3_l1, l1_mult["w_blur"], l1_mult["w_sharpen"])
    print(
        f"\n[Level-1 Direct 3-Class (140-dim Rich CV)] "
        f"macro_f1={l1_val_metrics['macro_f1']:.4f} "
        f"blur_f1={l1_val_metrics['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={l1_val_metrics['per_class']['sharpen']['f1-score']:.4f} "
        f"auc_ovr={l1_val_metrics['roc_auc_ovr_macro']:.4f} "
        f"act_PR={l1_val_metrics['active_pr_auc']:.4f}",
        flush=True,
    )

    # Level-2: Spatial & Scene-Relative Stacking GBDT (strictly out-of-fold!)
    print("\n=== Level 2: Spatial & Scene-Relative Stacking GBDT (exploiting 71% 3x3 clustering) ===", flush=True)
    x_tr_l2 = build_level2_spatial_meta_features(oof_p3, oof_pa, x_tr_br)
    x_va_l2 = build_level2_spatial_meta_features(val_p3_l1, val_pa_l1, x_va_br)
    print(f"Level-2 meta-feature shapes: train={x_tr_l2.shape}, val={x_va_l2.shape}", flush=True)

    oof_p3_l2 = np.zeros((len(y_train), 3), dtype=np.float64)
    val_p3_l2_folds = []
    l2_models = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr_l2, y_train, groups=scene_groups), 1):
        m_l2_a = HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.03, min_samples_leaf=50,
            l2_regularization=8.0, random_state=args.seed + 200 + fold,
        )
        m_l2_b = HistGradientBoostingClassifier(
            max_iter=300, max_depth=7, learning_rate=0.03, min_samples_leaf=40,
            l2_regularization=10.0, random_state=args.seed + 300 + fold,
        )
        m_l2_a.fit(x_tr_l2[tr_idx], y_train[tr_idx])
        m_l2_b.fit(x_tr_l2[tr_idx], y_train[tr_idx])
        oof_p3_l2[va_idx] = 0.5 * (
            m_l2_a.predict_proba(x_tr_l2[va_idx]) + m_l2_b.predict_proba(x_tr_l2[va_idx])
        )
        val_p3_l2_folds.append(
            0.5 * (m_l2_a.predict_proba(x_va_l2) + m_l2_b.predict_proba(x_va_l2))
        )
        l2_models.append((m_l2_a, m_l2_b))

    val_p3_l2 = np.mean(val_p3_l2_folds, axis=0)
    l2_mult = optimize_class_multipliers_oof(oof_p3_l2, y_train)
    l2_val_metrics = eval_predictions(y_val, val_p3_l2, l2_mult["w_blur"], l2_mult["w_sharpen"])

    # Also evaluate blend of Level-1 + Level-2
    oof_blend = 0.3 * oof_p3 + 0.7 * oof_p3_l2
    val_blend = 0.3 * val_p3_l1 + 0.7 * val_p3_l2
    blend_mult = optimize_class_multipliers_oof(oof_blend, y_train)
    blend_val_metrics = eval_predictions(y_val, val_blend, blend_mult["w_blur"], blend_mult["w_sharpen"])

    print(
        f"\n[Level-2 Spatial Stacking GBDT]\n"
        f"  OOF tuned: w_blur={l2_mult['w_blur']:.2f}, w_sharpen={l2_mult['w_sharpen']:.2f} "
        f"(OOF macro_f1={l2_mult['macro_f1']:.4f}, blur={l2_mult['blur_f1']:.4f}, sharp={l2_mult['sharpen_f1']:.4f})\n"
        f"  VAL:       macro_f1={l2_val_metrics['macro_f1']:.4f} "
        f"keep_f1={l2_val_metrics['per_class']['keep']['f1-score']:.4f} "
        f"blur_f1={l2_val_metrics['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={l2_val_metrics['per_class']['sharpen']['f1-score']:.4f}\n"
        f"             bal_acc={l2_val_metrics['balanced_accuracy']:.4f} "
        f"auc_ovr={l2_val_metrics['roc_auc_ovr_macro']:.4f} "
        f"act_PR={l2_val_metrics['active_pr_auc']:.4f} "
        f"blur_PR={l2_val_metrics['blur_pr_auc']:.4f} "
        f"sharp_PR={l2_val_metrics['sharpen_pr_auc']:.4f}",
        flush=True,
    )
    print(
        f"\n[Blend 0.3*L1 + 0.7*L2]\n"
        f"  VAL:       macro_f1={blend_val_metrics['macro_f1']:.4f} "
        f"blur_f1={blend_val_metrics['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={blend_val_metrics['per_class']['sharpen']['f1-score']:.4f} "
        f"bal_acc={blend_val_metrics['balanced_accuracy']:.4f} "
        f"auc_ovr={blend_val_metrics['roc_auc_ovr_macro']:.4f} "
        f"act_PR={blend_val_metrics['active_pr_auc']:.4f}",
        flush=True,
    )

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"l2_models": l2_models, "l2_mult": l2_mult, "blend_mult": blend_mult},
        models_dir / "spatial_stacking_l2.joblib",
    )

    out = {
        "n_l1_features": int(x_train.shape[1]),
        "n_l2_features": int(x_tr_l2.shape[1]),
        "l1_oof_multipliers": l1_mult,
        "l1_val_metrics": l1_val_metrics,
        "l2_oof_multipliers": l2_mult,
        "l2_val_metrics": l2_val_metrics,
        "blend_oof_multipliers": blend_mult,
        "blend_val_metrics": blend_val_metrics,
        "total_seconds": round(time.monotonic() - t_start, 2),
    }
    dump_json(args.output_dir / "metrics_spatial_stacking_3class.json", out)
    print(f"\nSaved -> {args.output_dir / 'metrics_spatial_stacking_3class.json'}", flush=True)


if __name__ == "__main__":
    main()
