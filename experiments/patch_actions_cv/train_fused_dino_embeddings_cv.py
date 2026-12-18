"""Fused (Classical CV + Frozen DINOv2 Patch Embeddings) non-MLP pipeline for Algorithm A.

Pipeline: images -> (140-dim classical CV features, DINOv2 ViT-S/14 patch embeddings + semantic
saliency) -> Stage-1 Change Detector + Stage-2 Blur/Sharpen Direction & Level + L1/L2 3-Class Stack.
Strictly NO MLP (uses HistGradientBoosting, CustomLossGBDT, ExtraTrees, LogisticRegression).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.context_features import add_spatial_context_features
from src.cv_algorithms.dinov2_embeddings import extract_split_dinov2, load_dinov2_encoder
from src.cv_algorithms.features import GRID_COLS, GRID_ROWS
from experiments.patch_actions_cv.train_spatial_stacking_3class import (
    build_level2_spatial_meta_features,
    eval_predictions,
    optimize_class_multipliers_oof,
)
from experiments.patch_actions_cv.train_two_stage_custom_loss import (
    extract_signed_amounts_and_consensus,
)
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_SCENE = 4 * GRID_ROWS * GRID_COLS  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def load_or_extract_dinov2(
    dataset_root: Path,
    output_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract and cache DINOv2 patch embeddings (384-dim fp16) and 6-dim semantic saliency."""
    cache_path = output_dir / "dinov2_patch_embeddings_cache.npz"
    if cache_path.exists():
        print(f"Loading cached DINOv2 embeddings from {cache_path}", flush=True)
        with np.load(cache_path) as d:
            return d["emb_train"], d["sal_train"], d["emb_val"], d["sal_val"]

    model, device = load_dinov2_encoder()
    print(f"Loaded frozen DINOv2 ViT-S/14 Reg4 on device={device}", flush=True)
    emb_tr, sal_tr = extract_split_dinov2(dataset_root, "train", model, device)
    emb_va, sal_va = extract_split_dinov2(dataset_root, "val", model, device)
    np.savez(
        cache_path,
        emb_train=emb_tr,
        sal_train=sal_tr,
        emb_val=emb_va,
        sal_val=sal_va,
    )
    print(f"Cached DINOv2 embeddings -> {cache_path}", flush=True)
    return emb_tr, sal_tr, emb_va, sal_va


def fit_transform_pca(
    emb_train: np.ndarray,
    emb_val: np.ndarray,
    n_components: int = 48,
    batch_size: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray, IncrementalPCA]:
    """Fit IncrementalPCA strictly on train DINOv2 patch embeddings and transform train/val."""
    ipca = IncrementalPCA(n_components=n_components)
    for start in range(0, len(emb_train), batch_size):
        ipca.partial_fit(emb_train[start : start + batch_size].astype(np.float32))

    tr_pca = np.empty((len(emb_train), n_components), dtype=np.float32)
    for start in range(0, len(emb_train), batch_size):
        tr_pca[start : start + batch_size] = ipca.transform(
            emb_train[start : start + batch_size].astype(np.float32)
        )

    va_pca = np.empty((len(emb_val), n_components), dtype=np.float32)
    for start in range(0, len(emb_val), batch_size):
        va_pca[start : start + batch_size] = ipca.transform(
            emb_val[start : start + batch_size].astype(np.float32)
        )

    var_ratio = float(ipca.explained_variance_ratio_.sum())
    print(f"DINOv2 IncrementalPCA({n_components}): explained variance = {var_ratio:.3f}", flush=True)
    return tr_pca, va_pca, ipca


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--pca-dim", type=int, default=48)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.monotonic()
    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, y_train = d["x_train"], d["y_train"]
        x_va_base, y_val = d["x_val"], d["y_val"]
    with np.load(args.output_dir / "rich_cv_features_cache.npz") as d:
        x_tr_rich, x_va_rich = d["x_train_rich"], d["x_val_rich"]

    emb_tr, sal_tr, emb_va, sal_va = load_or_extract_dinov2(args.dataset_dir, args.output_dir)
    tr_pca, va_pca, ipca = fit_transform_pca(emb_tr, emb_va, n_components=args.pca_dim)

    # Fused dense-grid feature matrix: 140 classical CV + 6 DINOv2 saliency + 48 DINOv2 PCA = 194 dims
    x_tr_cv = np.concatenate([add_spatial_context_features(x_tr_base), x_tr_rich], axis=1).astype(np.float32)
    x_va_cv = np.concatenate([add_spatial_context_features(x_va_base), x_va_rich], axis=1).astype(np.float32)
    x_train = np.concatenate([x_tr_cv, sal_tr, tr_pca], axis=1).astype(np.float32)
    x_val = np.concatenate([x_va_cv, sal_va, va_pca], axis=1).astype(np.float32)
    x_tr_br = np.concatenate([x_tr_base, x_tr_rich], axis=1).astype(np.float32)
    x_va_br = np.concatenate([x_va_base, x_va_rich], axis=1).astype(np.float32)
    print(f"Fused feature shapes: train={x_train.shape}, val={x_val.shape}", flush=True)

    # =========================================================================
    # TEST A: Stage-2 Blur vs Sharpen on FULL 384-dim DINOv2 + 140-dim CV (530 dims!)
    # =========================================================================
    print("\n=== Stage-2 Active Direction (blur vs sharpen) with FULL 384-dim DINOv2 + CV ===", flush=True)
    rec_amt_tr, cons_amt_tr, cons_w_tr = extract_signed_amounts_and_consensus(args.dataset_dir, "train")
    tr_rec_mask = y_train > 0
    tr_cons_mask = (np.abs(cons_amt_tr) >= 0.4) & (cons_w_tr >= 1.0)
    tr_s2_mask = tr_rec_mask | tr_cons_mask
    va_act_mask = y_val > 0

    x_tr_s2_full = np.concatenate(
        [x_tr_cv[tr_s2_mask], sal_tr[tr_s2_mask], emb_tr[tr_s2_mask].astype(np.float32)], axis=1
    )
    x_va_s2_full = np.concatenate(
        [x_va_cv[va_act_mask], sal_va[va_act_mask], emb_va[va_act_mask].astype(np.float32)], axis=1
    )
    amt_tr_s2 = np.where(tr_rec_mask[tr_s2_mask], rec_amt_tr[tr_s2_mask], cons_amt_tr[tr_s2_mask])
    y_tr_dir = (amt_tr_s2 > 0).astype(np.int64)
    y_va_dir = (y_val[va_act_mask] == 2).astype(np.int64)
    w_tr_s2 = cons_w_tr[tr_s2_mask] * (0.6 + 0.8 * np.abs(amt_tr_s2))

    s2_models = {
        "logreg_l2": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(alpha=20.0, max_iter=1000, random_state=args.seed)),
        ]) if "alpha" in LogisticRegression().get_params() else Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, max_iter=1000, random_state=args.seed)),
        ]),
        "hgb_full": HistGradientBoostingClassifier(
            max_iter=250, max_depth=5, learning_rate=0.03, min_samples_leaf=25,
            l2_regularization=10.0, random_state=args.seed,
        ),
        "et_full": ExtraTreesClassifier(
            n_estimators=400, max_depth=14, min_samples_leaf=6, n_jobs=-1, random_state=args.seed
        ),
    }

    s2_val_probs = {}
    s2_results = {}
    for name, m in s2_models.items():
        if name == "logreg_l2":
            m.fit(x_tr_s2_full, y_tr_dir, clf__sample_weight=w_tr_s2)
        else:
            m.fit(x_tr_s2_full, y_tr_dir, sample_weight=w_tr_s2)
        p = m.predict_proba(x_va_s2_full)[:, 1]
        s2_val_probs[name] = p
        preds = (p >= 0.5).astype(int)
        s2_results[name] = {
            "accuracy": float(accuracy_score(y_va_dir, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_va_dir, preds)),
            "macro_f1": float(f1_score(y_va_dir, preds, average="macro", zero_division=0)),
            "roc_auc": float(roc_auc_score(y_va_dir, p)),
        }
        print(
            f"  [S2 {name:10s}] acc={s2_results[name]['accuracy']:.4f} "
            f"bal_acc={s2_results[name]['balanced_accuracy']:.4f} "
            f"macro_f1={s2_results[name]['macro_f1']:.4f} "
            f"auc={s2_results[name]['roc_auc']:.4f}",
            flush=True,
        )

    p_ens_s2 = np.mean(list(s2_val_probs.values()), axis=0)
    preds_ens_s2 = (p_ens_s2 >= 0.5).astype(int)
    s2_results["ensemble"] = {
        "accuracy": float(accuracy_score(y_va_dir, preds_ens_s2)),
        "balanced_accuracy": float(balanced_accuracy_score(y_va_dir, preds_ens_s2)),
        "macro_f1": float(f1_score(y_va_dir, preds_ens_s2, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_va_dir, p_ens_s2)),
    }
    print(
        f"  [S2 ensemble  ] acc={s2_results['ensemble']['accuracy']:.4f} "
        f"bal_acc={s2_results['ensemble']['balanced_accuracy']:.4f} "
        f"macro_f1={s2_results['ensemble']['macro_f1']:.4f} "
        f"auc={s2_results['ensemble']['roc_auc']:.4f}",
        flush=True,
    )

    # =========================================================================
    # TEST B: Full-Grid Level-1 + Level-2 Spatial Stacking on Fused 194-dim Features
    # =========================================================================
    print(f"\n=== Level 1: {args.folds}-Fold Scene-Grouped OOF on Fused 194-dim (CV + DINOv2) ===", flush=True)
    n_train_scenes = len(y_train) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)
    y_tr_act = (y_train > 0).astype(np.int64)

    gkf = GroupKFold(n_splits=args.folds)
    oof_p3 = np.zeros((len(y_train), 3), dtype=np.float64)
    oof_pa = np.zeros(len(y_train), dtype=np.float64)
    val_p3_folds = []
    val_pa_folds = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_train, y_train, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        m3 = HistGradientBoostingClassifier(
            max_iter=400, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + fold,
        )
        m3.fit(x_train[tr_idx], y_train[tr_idx])
        oof_p3[va_idx] = m3.predict_proba(x_train[va_idx])
        val_p3_folds.append(m3.predict_proba(x_val))

        ma = HistGradientBoostingClassifier(
            max_iter=400, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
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

    # Level-2 Spatial Stacking
    print("\n=== Level 2: Spatial & Scene-Relative Stacking on Fused (CV + DINOv2) ===", flush=True)
    x_tr_l2 = build_level2_spatial_meta_features(oof_p3, oof_pa, x_tr_br)
    x_va_l2 = build_level2_spatial_meta_features(val_p3_l1, val_pa_l1, x_va_br)

    oof_p3_l2 = np.zeros((len(y_train), 3), dtype=np.float64)
    val_p3_l2_folds = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr_l2, y_train, groups=scene_groups), 1):
        m_a = HistGradientBoostingClassifier(
            max_iter=300, max_depth=5, learning_rate=0.03, min_samples_leaf=50,
            l2_regularization=8.0, random_state=args.seed + 200 + fold,
        )
        m_b = HistGradientBoostingClassifier(
            max_iter=300, max_depth=7, learning_rate=0.03, min_samples_leaf=40,
            l2_regularization=10.0, random_state=args.seed + 300 + fold,
        )
        m_a.fit(x_tr_l2[tr_idx], y_train[tr_idx])
        m_b.fit(x_tr_l2[tr_idx], y_train[tr_idx])
        oof_p3_l2[va_idx] = 0.5 * (
            m_a.predict_proba(x_tr_l2[va_idx]) + m_b.predict_proba(x_tr_l2[va_idx])
        )
        val_p3_l2_folds.append(
            0.5 * (m_a.predict_proba(x_va_l2) + m_b.predict_proba(x_va_l2))
        )

    val_p3_l2 = np.mean(val_p3_l2_folds, axis=0)
    oof_blend = 0.3 * oof_p3 + 0.7 * oof_p3_l2
    val_blend = 0.3 * val_p3_l1 + 0.7 * val_p3_l2

    l1_mult = optimize_class_multipliers_oof(oof_p3, y_train)
    l2_mult = optimize_class_multipliers_oof(oof_p3_l2, y_train)
    bl_mult = optimize_class_multipliers_oof(oof_blend, y_train)

    l1_m = eval_predictions(y_val, val_p3_l1, l1_mult["w_blur"], l1_mult["w_sharpen"])
    l2_m = eval_predictions(y_val, val_p3_l2, l2_mult["w_blur"], l2_mult["w_sharpen"])
    bl_m = eval_predictions(y_val, val_blend, bl_mult["w_blur"], bl_mult["w_sharpen"])

    # Stage-1 active detection F1 on val (threshold tuned on OOF)
    y_va_act = (y_val > 0).astype(int)
    best_tau, best_oof_af1 = 0.2, -1.0
    for tau in np.linspace(0.05, 0.60, 56):
        af1 = float(f1_score(y_tr_act, (oof_pa >= tau).astype(int), zero_division=0))
        if af1 > best_oof_af1:
            best_oof_af1, best_tau = af1, float(tau)
    ap, ar, af1, _ = precision_recall_fscore_support(
        y_va_act, (val_pa_l1 >= best_tau).astype(int), average="binary", zero_division=0
    )

    print(
        f"\n=== FUSED (Classical CV + Frozen DINOv2) Validation Results (186,240 patches) ===\n"
        f"  [Active Detector]  P={ap:.4f} R={ar:.4f} F1={af1:.4f} PR-AUC={average_precision_score(y_va_act, val_pa_l1):.4f}\n"
        f"  [L1 Direct 3-Cls]  macro_f1={l1_m['macro_f1']:.4f} blur_f1={l1_m['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={l1_m['per_class']['sharpen']['f1-score']:.4f} auc_ovr={l1_m['roc_auc_ovr_macro']:.4f}\n"
        f"  [L2 Spatial Stack] macro_f1={l2_m['macro_f1']:.4f} blur_f1={l2_m['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={l2_m['per_class']['sharpen']['f1-score']:.4f} auc_ovr={l2_m['roc_auc_ovr_macro']:.4f} "
        f"act_PR={l2_m['active_pr_auc']:.4f}\n"
        f"  [Blend 0.3L1+0.7L2] macro_f1={bl_m['macro_f1']:.4f} blur_f1={bl_m['per_class']['blur']['f1-score']:.4f} "
        f"sharpen_f1={bl_m['per_class']['sharpen']['f1-score']:.4f} auc_ovr={bl_m['roc_auc_ovr_macro']:.4f} "
        f"act_PR={bl_m['active_pr_auc']:.4f} blur_PR={bl_m['blur_pr_auc']:.4f} sharp_PR={bl_m['sharpen_pr_auc']:.4f}",
        flush=True,
    )

    out = {
        "n_fused_features": int(x_train.shape[1]),
        "stage2_full_dinov2_direction": s2_results,
        "stage1_active_val": {
            "tau": best_tau,
            "precision": float(ap),
            "recall": float(ar),
            "f1": float(af1),
            "pr_auc": float(average_precision_score(y_va_act, val_pa_l1)),
        },
        "l1_val_metrics": l1_m,
        "l2_val_metrics": l2_m,
        "blend_val_metrics": bl_m,
        "total_seconds": round(time.monotonic() - t_start, 2),
    }
    dump_json(args.output_dir / "metrics_fused_dinov2_cv.json", out)
    joblib.dump({"ipca": ipca, "s2_models": s2_models, "blend_mult": bl_mult}, args.output_dir / "models/fused_dinov2_s2_and_pca.joblib")
    print(f"Saved -> {args.output_dir / 'metrics_fused_dinov2_cv.json'}", flush=True)


if __name__ == "__main__":
    main()
