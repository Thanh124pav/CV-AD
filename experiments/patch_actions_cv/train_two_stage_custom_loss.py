"""Two-stage custom-loss non-MLP pipeline:
  Stage 1: Detach patches that need changing using Custom Focal + Soft-F1/Tversky Loss GBDT.
  Stage 2: Predict blur vs. sharpen direction AND blur/sharpen level (-1.0, -0.5, +0.5, +1.0)
           using oracle_near_optimal consensus weighting on detached patches.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.context_features import add_spatial_context_features
from src.cv_algorithms.custom_loss_gbdt import CustomLossGBDT, FocalTverskyLoss
from src.cv_algorithms.features import CAMERAS, GRID_COLS, GRID_ROWS, PATCH_SIZE
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_SCENE = 4 * GRID_ROWS * GRID_COLS  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"

LEVEL_CLASSES = (-1.0, -0.5, 0.5, 1.0)
LEVEL_NAMES = ("strong_blur_-1.0", "mild_blur_-0.5", "mild_sharpen_+0.5", "strong_sharpen_+1.0")


def _nearest_level_idx(amount: float) -> int:
    return int(np.argmin([abs(amount - lv) for lv in LEVEL_CLASSES]))


def extract_signed_amounts_and_consensus(
    dataset_root: Path,
    split: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-patch `(rec_amount, consensus_amount, consensus_weight)` aligned with the 960-patch grid."""
    manifest_path = dataset_root / "manifests" / f"{split}.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines()]
    rows = [r for r in rows if r.get("quality_supervision_mask")]

    # Precompute grid boxes once (12x20)
    gx0 = np.tile(np.arange(GRID_COLS) * PATCH_SIZE, GRID_ROWS)
    gy0 = np.repeat(np.arange(GRID_ROWS) * PATCH_SIZE, GRID_COLS)
    gx1 = gx0 + PATCH_SIZE
    gy1 = gy0 + PATCH_SIZE
    g_area = float(PATCH_SIZE * PATCH_SIZE)

    n_total = len(rows) * PATCHES_PER_SCENE
    rec_amount = np.zeros(n_total, dtype=np.float32)
    cons_amount = np.zeros(n_total, dtype=np.float32)
    cons_weight = np.ones(n_total, dtype=np.float32)

    for s_idx, row in enumerate(rows):
        ann = json.loads((dataset_root / row["label"]).read_text())
        rec_patches = (ann.get("recommended") or {}).get("patches") or []
        near_cfgs = ann.get("oracle_near_optimal") or []

        # Aggregate oracle_near_optimal amounts per (cam, patch_idx)
        near_votes: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
        for cfg in near_cfgs:
            for p in cfg.get("patches") or []:
                c_idx = CAMERAS.index(p["camera"])
                px0, py0, px1, py1 = p["bbox_xyxy_resized"]
                ix0, iy0 = np.maximum(gx0, px0), np.maximum(gy0, py0)
                ix1, iy1 = np.minimum(gx1, px1), np.minimum(gy1, py1)
                frac = (np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)) / g_area
                for g_i in np.where(frac >= 0.25)[0]:
                    near_votes[(c_idx, int(g_i))].append(float(p["amount"]))

        base_offset = s_idx * PATCHES_PER_SCENE

        # Fill recommended amounts
        for p in rec_patches:
            c_idx = CAMERAS.index(p["camera"])
            px0, py0, px1, py1 = p["bbox_xyxy_resized"]
            ix0, iy0 = np.maximum(gx0, px0), np.maximum(gy0, py0)
            ix1, iy1 = np.minimum(gx1, px1), np.minimum(gy1, py1)
            frac = (np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)) / g_area
            for g_i in np.where(frac >= 0.25)[0]:
                flat_i = base_offset + c_idx * (GRID_ROWS * GRID_COLS) + int(g_i)
                rec_amount[flat_i] = float(p["amount"])

        # Fill consensus amount & weight across near-optimal configs
        n_cfgs = max(1, len(near_cfgs))
        for (c_idx, g_i), amts in near_votes.items():
            flat_i = base_offset + c_idx * (GRID_ROWS * GRID_COLS) + g_i
            mean_a = float(np.mean(amts))
            freq = len(amts) / float(n_cfgs)
            same_sign = sum(1 for a in amts if a * mean_a > 0) / float(len(amts))
            cons_amount[flat_i] = mean_a
            # Higher weight for strong, consistent consensus patches
            cons_weight[flat_i] = float(0.5 + 1.5 * freq * same_sign * (0.5 + 0.5 * abs(mean_a)))

    return rec_amount, cons_amount, cons_weight


def build_hard_negative_pool(
    x_train: np.ndarray,
    y_active: np.ndarray,
    seed: int = 42,
    neg_ratio: int = 12,
) -> np.ndarray:
    """Combine all active patches + hard negatives (top scored by quick BCE GBDT) + random negatives."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_active == 1)[0]
    neg_idx = np.where(y_active == 0)[0]

    # Quick scout model to mine the hardest false-positive road/vehicle negatives
    scout = HistGradientBoostingClassifier(
        max_iter=150, max_depth=6, learning_rate=0.06, min_samples_leaf=40, random_state=seed
    )
    scout.fit(x_train, y_active)
    neg_scores = scout.predict_proba(x_train[neg_idx])[:, 1]

    n_hard = min(len(neg_idx) // 2, len(pos_idx) * (neg_ratio // 2))
    n_rand = min(len(neg_idx) - n_hard, len(pos_idx) * (neg_ratio - neg_ratio // 2))
    hard_order = np.argsort(-neg_scores)
    hard_neg = neg_idx[hard_order[:n_hard]]
    rem_neg = neg_idx[hard_order[n_hard:]]
    rand_neg = rng.choice(rem_neg, size=n_rand, replace=False)

    pool = np.concatenate([pos_idx, hard_neg, rand_neg])
    rng.shuffle(pool)
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, y_train = d["x_train"], d["y_train"]
        x_va_base, y_val = d["x_val"], d["y_val"]
    with np.load(args.output_dir / "rich_cv_features_cache.npz") as d:
        x_tr_rich, x_va_rich = d["x_train_rich"], d["x_val_rich"]

    print("Assembling 140-dim rich + spatial-context CV features...", flush=True)
    x_train = np.concatenate([add_spatial_context_features(x_tr_base), x_tr_rich], axis=1).astype(np.float32)
    x_val = np.concatenate([add_spatial_context_features(x_va_base), x_va_rich], axis=1).astype(np.float32)

    rec_amt_tr, cons_amt_tr, cons_w_tr = extract_signed_amounts_and_consensus(args.dataset_dir, "train")
    rec_amt_va, _, _ = extract_signed_amounts_and_consensus(args.dataset_dir, "val")

    y_tr_act = (y_train > 0).astype(np.int64)
    y_va_act = (y_val > 0).astype(np.int64)

    # =========================================================================
    # STAGE 1: Custom Focal + Soft-F1/Tversky Loss Change Detector
    # =========================================================================
    print("\n=== Stage 1: Training Custom Focal + Soft-F1/Tversky Loss Change Detector ===", flush=True)
    n_train_scenes = len(y_train) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)

    # 3-fold scene-grouped OOF to select optimal Stage-1 threshold without val leakage
    gkf = GroupKFold(n_splits=3)
    oof_p_custom = np.zeros(len(y_train), dtype=np.float64)
    oof_p_bce = np.zeros(len(y_train), dtype=np.float64)
    val_p_custom_folds = []
    val_p_bce_folds = []

    loss_fn = FocalTverskyLoss(gamma=2.0, alpha_pos=3.0, lambda_tversky=2.0, alpha_fp=0.5, beta_fn=0.5)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_train, y_tr_act, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        # Hard-negative mining inside train fold only
        pool_local = build_hard_negative_pool(x_train[tr_idx], y_tr_act[tr_idx], seed=args.seed + fold, neg_ratio=14)
        pool_idx = tr_idx[pool_local]

        custom_gbdt = CustomLossGBDT(
            loss_fn=loss_fn,
            n_estimators=100,
            learning_rate=0.07,
            max_depth=5,
            min_samples_leaf=30,
            l2_reg=8.0,
            subsample=0.8,
            colsample=0.65,
            random_state=args.seed + fold,
        )
        custom_gbdt.fit(x_train[pool_idx], y_tr_act[pool_idx])
        oof_p_custom[va_idx] = custom_gbdt.predict_proba(x_train[va_idx])[:, 1]
        val_p_custom_folds.append(custom_gbdt.predict_proba(x_val)[:, 1])

        # Reference full-grid BCE HGB for ensemble stability
        bce_gbdt = HistGradientBoostingClassifier(
            max_iter=350, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + 50 + fold,
        )
        bce_gbdt.fit(x_train[tr_idx], y_tr_act[tr_idx])
        oof_p_bce[va_idx] = bce_gbdt.predict_proba(x_train[va_idx])[:, 1]
        val_p_bce_folds.append(bce_gbdt.predict_proba(x_val)[:, 1])

        ap_c = average_precision_score(y_tr_act[va_idx], oof_p_custom[va_idx])
        ap_b = average_precision_score(y_tr_act[va_idx], oof_p_bce[va_idx])
        print(
            f"  Fold {fold}/3: custom_FocalTversky_PR={ap_c:.4f}, bce_PR={ap_b:.4f}, "
            f"final_loss={custom_gbdt.loss_history_[-1]:.4f} ({time.monotonic()-f_t0:.1f}s)",
            flush=True,
        )

    # Blend custom Focal+Tversky detector with full-grid BCE detector
    oof_p_s1 = 0.5 * oof_p_custom + 0.5 * oof_p_bce
    val_p_custom = np.mean(val_p_custom_folds, axis=0)
    val_p_bce = np.mean(val_p_bce_folds, axis=0)
    val_p_s1 = 0.5 * val_p_custom + 0.5 * val_p_bce

    # Tune Stage-1 threshold strictly on train OOF for maximum Active F1
    best_tau_s1, best_oof_s1_f1 = 0.5, -1.0
    for tau in np.linspace(0.05, 0.70, 66):
        f1 = float(f1_score(y_tr_act, (oof_p_s1 >= tau).astype(int), zero_division=0))
        if f1 > best_oof_s1_f1:
            best_oof_s1_f1, best_tau_s1 = f1, float(tau)

    val_pred_act = (val_p_s1 >= best_tau_s1).astype(int)
    s1_p, s1_r, s1_f1, _ = precision_recall_fscore_support(y_va_act, val_pred_act, average="binary", zero_division=0)
    s1_metrics = {
        "oof_best_tau": best_tau_s1,
        "oof_best_active_f1": best_oof_s1_f1,
        "val_custom_only_pr_auc": float(average_precision_score(y_va_act, val_p_custom)),
        "val_bce_only_pr_auc": float(average_precision_score(y_va_act, val_p_bce)),
        "val_blend_pr_auc": float(average_precision_score(y_va_act, val_p_s1)),
        "val_blend_roc_auc": float(roc_auc_score(y_va_act, val_p_s1)),
        "val_active_precision": float(s1_p),
        "val_active_recall": float(s1_r),
        "val_active_f1": float(s1_f1),
        "val_detached_count": int(val_pred_act.sum()),
        "val_true_active_count": int(y_va_act.sum()),
    }
    print(
        f"\n[Stage-1 Change Detector on Val (186,240 patches)]\n"
        f"  PR-AUC: custom_FocalTversky={s1_metrics['val_custom_only_pr_auc']:.4f}, "
        f"bce={s1_metrics['val_bce_only_pr_auc']:.4f}, blend={s1_metrics['val_blend_pr_auc']:.4f}\n"
        f"  Active P={s1_p:.4f}, R={s1_r:.4f}, F1={s1_f1:.4f} "
        f"(detached {val_pred_act.sum()} vs true {y_va_act.sum()})",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Blur vs. Sharpen Direction + 4-Level Classifier & Amount Regressor
    # =========================================================================
    print("\n=== Stage 2: Training Blur/Sharpen Direction & Level Models (with oracle_near_optimal consensus) ===", flush=True)
    # Harvest BOTH recommended active patches AND high-consensus near-optimal train patches
    tr_rec_mask = y_train > 0
    tr_cons_mask = (np.abs(cons_amt_tr) >= 0.4) & (cons_w_tr >= 1.0)
    tr_s2_mask = tr_rec_mask | tr_cons_mask

    x_tr_s2 = x_train[tr_s2_mask]
    amt_tr_s2 = np.where(tr_rec_mask[tr_s2_mask], rec_amt_tr[tr_s2_mask], cons_amt_tr[tr_s2_mask])
    y_tr_dir = (amt_tr_s2 > 0).astype(np.int64)
    y_tr_lvl = np.array([_nearest_level_idx(float(a)) for a in amt_tr_s2], dtype=np.int64)
    w_tr_s2 = cons_w_tr[tr_s2_mask] * (0.6 + 0.8 * np.abs(amt_tr_s2))
    print(
        f"Stage-2 train pool: {len(y_tr_dir)} patches "
        f"(rec={int(tr_rec_mask.sum())}, expanded_with_consensus={len(y_tr_dir)}, "
        f"blur={(y_tr_dir==0).sum()}, sharpen={(y_tr_dir==1).sum()})",
        flush=True,
    )

    # Stage 2A: Direction classifier (Custom FocalTversky GBDT + weighted HGB + ExtraTrees)
    dir_custom = CustomLossGBDT(
        loss_fn=FocalTverskyLoss(gamma=1.5, alpha_pos=1.1, lambda_tversky=1.0, alpha_fp=0.5, beta_fn=0.5),
        n_estimators=120, learning_rate=0.05, max_depth=4, min_samples_leaf=20,
        l2_reg=10.0, subsample=0.8, colsample=0.6, random_state=args.seed,
    )
    dir_custom.fit(x_tr_s2, y_tr_dir, sample_weight=w_tr_s2)

    dir_hgb = HistGradientBoostingClassifier(
        max_iter=250, max_depth=5, learning_rate=0.03, min_samples_leaf=25,
        l2_regularization=8.0, random_state=args.seed,
    )
    dir_hgb.fit(x_tr_s2, y_tr_dir, sample_weight=w_tr_s2)

    dir_et = ExtraTreesClassifier(
        n_estimators=400, max_depth=14, min_samples_leaf=6, n_jobs=-1, random_state=args.seed
    )
    dir_et.fit(x_tr_s2, y_tr_dir, sample_weight=w_tr_s2)

    # Stage 2B: 4-level classifier (-1.0, -0.5, +0.5, +1.0) & continuous signed level regressor
    lvl_clf = HistGradientBoostingClassifier(
        max_iter=250, max_depth=5, learning_rate=0.03, min_samples_leaf=25,
        l2_regularization=8.0, random_state=args.seed,
    )
    lvl_clf.fit(x_tr_s2, y_tr_lvl, sample_weight=w_tr_s2)

    amt_reg = HistGradientBoostingRegressor(
        max_iter=250, max_depth=5, learning_rate=0.03, min_samples_leaf=25,
        l2_regularization=8.0, random_state=args.seed,
    )
    amt_reg.fit(x_tr_s2, amt_tr_s2, sample_weight=w_tr_s2)

    # Evaluate Stage 2 on TRUE active val patches (oracle Stage 1)
    va_act_mask = y_val > 0
    x_va_act = x_val[va_act_mask]
    amt_va_act = rec_amt_va[va_act_mask]
    y_va_dir = (amt_va_act > 0).astype(np.int64)
    y_va_lvl = np.array([_nearest_level_idx(float(a)) for a in amt_va_act], dtype=np.int64)

    p_sharp_act = (
        0.35 * dir_custom.predict_proba(x_va_act)[:, 1]
        + 0.35 * dir_hgb.predict_proba(x_va_act)[:, 1]
        + 0.30 * dir_et.predict_proba(x_va_act)[:, 1]
    )
    pred_dir_act = (p_sharp_act >= 0.5).astype(int)
    pred_lvl_act = lvl_clf.predict(x_va_act)
    pred_amt_act = np.clip(amt_reg.predict(x_va_act), -1.0, 1.0)

    s2_metrics = {
        "dir_accuracy": float(accuracy_score(y_va_dir, pred_dir_act)),
        "dir_balanced_accuracy": float(balanced_accuracy_score(y_va_dir, pred_dir_act)),
        "dir_macro_f1": float(f1_score(y_va_dir, pred_dir_act, average="macro", zero_division=0)),
        "dir_roc_auc": float(roc_auc_score(y_va_dir, p_sharp_act)),
        "level4_accuracy": float(accuracy_score(y_va_lvl, pred_lvl_act)),
        "level4_balanced_accuracy": float(balanced_accuracy_score(y_va_lvl, pred_lvl_act)),
        "level4_macro_f1": float(f1_score(y_va_lvl, pred_lvl_act, average="macro", zero_division=0)),
        "amount_mae": float(mean_absolute_error(amt_va_act, pred_amt_act)),
        "amount_sign_acc": float(accuracy_score(y_va_dir, (pred_amt_act >= 0).astype(int))),
    }
    print(
        f"\n[Stage-2 on True Active Val Patches (n={len(y_va_dir)})]\n"
        f"  Direction (blur vs sharpen): acc={s2_metrics['dir_accuracy']:.4f}, "
        f"bal_acc={s2_metrics['dir_balanced_accuracy']:.4f}, auc={s2_metrics['dir_roc_auc']:.4f}\n"
        f"  4-Level (-1/-0.5/+0.5/+1):   acc={s2_metrics['level4_accuracy']:.4f}, "
        f"bal_acc={s2_metrics['level4_balanced_accuracy']:.4f}, macro_f1={s2_metrics['level4_macro_f1']:.4f}\n"
        f"  Amount Regressor:            MAE={s2_metrics['amount_mae']:.4f}, sign_acc={s2_metrics['amount_sign_acc']:.4f}",
        flush=True,
    )

    # =========================================================================
    # END-TO-END CASCADE: Stage 1 (detach) -> Stage 2 (classify blur/sharpen & level)
    # =========================================================================
    p_sharp_all = (
        0.35 * dir_custom.predict_proba(x_val)[:, 1]
        + 0.35 * dir_hgb.predict_proba(x_val)[:, 1]
        + 0.30 * dir_et.predict_proba(x_val)[:, 1]
    )
    e2e_preds = np.zeros(len(y_val), dtype=np.int64)
    e2e_preds[(val_pred_act == 1) & (p_sharp_all < 0.5)] = 1
    e2e_preds[(val_pred_act == 1) & (p_sharp_all >= 0.5)] = 2

    e2e_probs = np.stack([
        1.0 - val_p_s1,
        val_p_s1 * (1.0 - p_sharp_all),
        val_p_s1 * p_sharp_all,
    ], axis=1)
    e2e_probs = np.clip(e2e_probs, 1e-7, 1.0)
    e2e_probs /= e2e_probs.sum(axis=1, keepdims=True)

    e2e_report = classification_report(
        y_val, e2e_preds, target_names=["keep", "blur", "sharpen"], output_dict=True, zero_division=0
    )
    e2e_metrics = {
        "accuracy": float(accuracy_score(y_val, e2e_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, e2e_preds)),
        "macro_f1": float(f1_score(y_val, e2e_preds, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_val, e2e_probs, multi_class="ovr", average="macro")),
        "per_class": e2e_report,
    }
    print(
        f"\n=== End-to-End Two-Stage Custom-Loss Cascade on Val (186,240 patches) ===\n"
        f"  Macro F1={e2e_metrics['macro_f1']:.4f} | OvR AUC={e2e_metrics['roc_auc_ovr_macro']:.4f}\n"
        f"  keep:    P={e2e_report['keep']['precision']:.4f} R={e2e_report['keep']['recall']:.4f} F1={e2e_report['keep']['f1-score']:.4f}\n"
        f"  blur:    P={e2e_report['blur']['precision']:.4f} R={e2e_report['blur']['recall']:.4f} F1={e2e_report['blur']['f1-score']:.4f}\n"
        f"  sharpen: P={e2e_report['sharpen']['precision']:.4f} R={e2e_report['sharpen']['recall']:.4f} F1={e2e_report['sharpen']['f1-score']:.4f}",
        flush=True,
    )

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "stage1_tau": best_tau_s1,
            "stage2_dir_models": {"custom_ft": dir_custom, "hgb": dir_hgb, "et": dir_et},
            "stage2_level_clf": lvl_clf,
            "stage2_amount_reg": amt_reg,
        },
        models_dir / "two_stage_custom_loss.joblib",
    )

    out = {
        "stage1_change_detector": s1_metrics,
        "stage2_blur_sharpen_and_level": s2_metrics,
        "end_to_end_3class": e2e_metrics,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    dump_json(args.output_dir / "metrics_two_stage_custom_loss.json", out)
    print(f"Saved -> {args.output_dir / 'metrics_two_stage_custom_loss.json'}", flush=True)


if __name__ == "__main__":
    main()
