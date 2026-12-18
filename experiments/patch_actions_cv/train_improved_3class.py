"""Improved non-MLP 3-class dense grid model using multi-scale CV context, full-grid Stage-1
boosting, decoupled Stage-2 direction ensemble, and leak-free scene-grouped OOF threshold tuning.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.context_features import add_spatial_context_features, context_feature_names
from src.cv_algorithms.features import GRID_COLS, GRID_ROWS
from src.utils.io import dump_json

PATCHES_PER_SCENE = 4 * GRID_ROWS * GRID_COLS  # 960
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def _make_stage1_models(seed: int = 42) -> Dict[str, object]:
    """Full-grid binary active-vs-keep detectors (strictly non-MLP)."""
    return {
        "hgb_d6": HistGradientBoostingClassifier(
            max_iter=350,
            max_depth=6,
            learning_rate=0.04,
            min_samples_leaf=40,
            l2_regularization=2.0,
            random_state=seed,
        ),
        "hgb_d9": HistGradientBoostingClassifier(
            max_iter=350,
            max_depth=9,
            learning_rate=0.035,
            min_samples_leaf=30,
            l2_regularization=3.0,
            random_state=seed + 1,
        ),
        "hgb_balanced": HistGradientBoostingClassifier(
            max_iter=300,
            max_depth=7,
            learning_rate=0.04,
            min_samples_leaf=35,
            l2_regularization=2.0,
            class_weight="balanced",
            random_state=seed + 2,
        ),
    }


def _make_stage2_models(seed: int = 42) -> Dict[str, object]:
    """Active-patch blur-vs-sharpen classifiers (strictly non-MLP)."""
    return {
        "hgb_dir": HistGradientBoostingClassifier(
            max_iter=250,
            max_depth=6,
            learning_rate=0.03,
            min_samples_leaf=25,
            l2_regularization=5.0,
            class_weight="balanced",
            random_state=seed,
        ),
        "et_dir": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=6,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "rf_dir": RandomForestClassifier(
            n_estimators=400,
            max_depth=14,
            min_samples_leaf=6,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "lr_dir": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
    }


def _combine_probs(p_active: np.ndarray, p_sharpen_given_active: np.ndarray) -> np.ndarray:
    """Combine Stage-1 P(active) and Stage-2 P(sharpen|active) into 3-class probabilities."""
    p_keep = 1.0 - p_active
    p_blur = p_active * (1.0 - p_sharpen_given_active)
    p_sharp = p_active * p_sharpen_given_active
    probs = np.stack([p_keep, p_blur, p_sharp], axis=1)
    probs = np.clip(probs, 1e-7, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _predict_with_thresholds(
    p_active: np.ndarray,
    p_sharpen_given_active: np.ndarray,
    tau_active: float,
    tau_sharpen: float = 0.5,
) -> np.ndarray:
    preds = np.zeros(len(p_active), dtype=np.int64)
    is_active = p_active >= tau_active
    preds[is_active & (p_sharpen_given_active < tau_sharpen)] = 1
    preds[is_active & (p_sharpen_given_active >= tau_sharpen)] = 2
    return preds


def tune_thresholds_oof(
    oof_p_active: np.ndarray,
    oof_p_sharpen: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[dict, dict]:
    """Tune `(tau_active, tau_sharpen)` strictly on train OOF predictions."""
    best_f1 = {"score": -1.0, "tau_active": 0.5, "tau_sharpen": 0.5}
    best_bal = {"score": -1.0, "tau_active": 0.5, "tau_sharpen": 0.5}

    tau_grid = np.concatenate([
        np.linspace(0.01, 0.15, 29),
        np.linspace(0.16, 0.50, 18),
    ])
    sharpen_grid = np.linspace(0.42, 0.58, 9)

    for tau_a in tau_grid:
        for tau_s in sharpen_grid:
            preds = _predict_with_thresholds(oof_p_active, oof_p_sharpen, float(tau_a), float(tau_s))
            mf1 = float(f1_score(y_train, preds, average="macro", zero_division=0))
            bal = float(balanced_accuracy_score(y_train, preds))
            if mf1 > best_f1["score"]:
                best_f1 = {"score": mf1, "tau_active": float(tau_a), "tau_sharpen": float(tau_s)}
            if bal > best_bal["score"]:
                best_bal = {"score": bal, "tau_active": float(tau_a), "tau_sharpen": float(tau_s)}

    return best_f1, best_bal


def eval_3class(y_true: np.ndarray, preds: np.ndarray, probs: np.ndarray, p_active: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "active_roc_auc": float(roc_auc_score((y_true > 0).astype(int), p_active)),
        "active_pr_auc": float(average_precision_score((y_true > 0).astype(int), p_active)),
        "per_class": classification_report(
            y_true, preds, target_names=["keep", "blur", "sharpen"], output_dict=True, zero_division=0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cache_path = args.output_dir / "cv_features_cache.npz"
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Missing {cache_path}. Run experiments/patch_actions_cv/train_cv_classifiers.py first."
        )

    t0 = time.monotonic()
    with np.load(cache_path) as data:
        x_tr_base, y_train = data["x_train"], data["y_train"]
        x_va_base, y_val = data["x_val"], data["y_val"]

    print("Building 118-dim multi-scale spatial & center-surround CV features...", flush=True)
    x_train = add_spatial_context_features(x_tr_base)
    x_val = add_spatial_context_features(x_va_base)
    print(
        f"Features ready: train={x_train.shape}, val={x_val.shape} ({time.monotonic()-t0:.1f}s)",
        flush=True,
    )

    n_train_scenes = len(y_train) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)
    y_tr_active = (y_train > 0).astype(np.int64)

    # 5-fold scene-grouped OOF for leak-free threshold tuning
    print(f"\nRunning {args.folds}-fold scene-grouped OOF CV on full 598,080 train patches...", flush=True)
    gkf = GroupKFold(n_splits=args.folds)
    oof_p_active = np.zeros(len(y_train), dtype=np.float64)
    oof_p_sharpen = np.full(len(y_train), 0.5, dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_train, y_tr_active, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        # Stage 1: uncalibrated-prior full-grid HGB (gives well-calibrated true-prior probabilities!)
        s1_a = HistGradientBoostingClassifier(
            max_iter=350, max_depth=6, learning_rate=0.04, min_samples_leaf=40,
            l2_regularization=2.0, random_state=args.seed + fold,
        )
        s1_b = HistGradientBoostingClassifier(
            max_iter=350, max_depth=9, learning_rate=0.035, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + 100 + fold,
        )
        s1_a.fit(x_train[tr_idx], y_tr_active[tr_idx])
        s1_b.fit(x_train[tr_idx], y_tr_active[tr_idx])
        oof_p_active[va_idx] = 0.5 * (
            s1_a.predict_proba(x_train[va_idx])[:, 1]
            + s1_b.predict_proba(x_train[va_idx])[:, 1]
        )

        # Stage 2: active-patch blur vs sharpen ensemble
        tr_act = tr_idx[y_train[tr_idx] > 0]
        y_tr_dir = (y_train[tr_act] == 2).astype(np.int64)
        s2_preds = []
        for _, m in _make_stage2_models(seed=args.seed + fold).items():
            m.fit(x_train[tr_act], y_tr_dir)
            s2_preds.append(m.predict_proba(x_train[va_idx])[:, 1])
        oof_p_sharpen[va_idx] = np.mean(s2_preds, axis=0)

        fold_auc = roc_auc_score(y_tr_active[va_idx], oof_p_active[va_idx])
        fold_ap = average_precision_score(y_tr_active[va_idx], oof_p_active[va_idx])
        print(
            f"  Fold {fold}/{args.folds}: active_auc={fold_auc:.4f} active_pr_auc={fold_ap:.4f} "
            f"({time.monotonic()-f_t0:.1f}s)",
            flush=True,
        )

    best_f1_cfg, best_bal_cfg = tune_thresholds_oof(oof_p_active, oof_p_sharpen, y_train)
    print(
        f"\nTrain OOF optimal thresholds:\n"
        f"  Macro-F1 optimal:     tau_active={best_f1_cfg['tau_active']:.3f}, "
        f"tau_sharpen={best_f1_cfg['tau_sharpen']:.3f} (OOF macro_f1={best_f1_cfg['score']:.4f})\n"
        f"  Balanced-Acc optimal: tau_active={best_bal_cfg['tau_active']:.3f}, "
        f"tau_sharpen={best_bal_cfg['tau_sharpen']:.3f} (OOF bal_acc={best_bal_cfg['score']:.4f})",
        flush=True,
    )

    # Fit final full-train Stage-1 & Stage-2 ensembles
    print("\nTraining final full-train Stage-1 (active detector) & Stage-2 (direction) ensembles...", flush=True)
    t_fit = time.monotonic()
    s1_models = {
        "hgb_d6": HistGradientBoostingClassifier(
            max_iter=400, max_depth=6, learning_rate=0.04, min_samples_leaf=40,
            l2_regularization=2.0, random_state=args.seed,
        ),
        "hgb_d9": HistGradientBoostingClassifier(
            max_iter=400, max_depth=9, learning_rate=0.035, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + 1,
        ),
        "hgb_d11": HistGradientBoostingClassifier(
            max_iter=400, max_depth=11, learning_rate=0.03, min_samples_leaf=25,
            l2_regularization=4.0, random_state=args.seed + 2,
        ),
    }
    val_p_active_list = []
    for name, m in s1_models.items():
        m.fit(x_train, y_tr_active)
        val_p_active_list.append(m.predict_proba(x_val)[:, 1])
    val_p_active = np.mean(val_p_active_list, axis=0)

    tr_act_mask = y_train > 0
    y_tr_dir = (y_train[tr_act_mask] == 2).astype(np.int64)
    s2_models = _make_stage2_models(seed=args.seed)
    val_p_sharpen_list = []
    for name, m in s2_models.items():
        m.fit(x_train[tr_act_mask], y_tr_dir)
        val_p_sharpen_list.append(m.predict_proba(x_val)[:, 1])
    val_p_sharpen = np.mean(val_p_sharpen_list, axis=0)
    fit_sec = time.monotonic() - t_fit

    # Evaluate Stage-2 direction on val active patches
    va_act_mask = y_val > 0
    y_va_dir = (y_val[va_act_mask] == 2).astype(np.int64)
    va_dir_probs = val_p_sharpen[va_act_mask]
    va_dir_preds = (va_dir_probs >= best_f1_cfg["tau_sharpen"]).astype(np.int64)
    stage2_metrics = {
        "accuracy": float(accuracy_score(y_va_dir, va_dir_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_va_dir, va_dir_preds)),
        "macro_f1": float(f1_score(y_va_dir, va_dir_preds, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_va_dir, va_dir_probs)),
    }

    val_probs = _combine_probs(val_p_active, val_p_sharpen)
    preds_f1 = _predict_with_thresholds(
        val_p_active, val_p_sharpen, best_f1_cfg["tau_active"], best_f1_cfg["tau_sharpen"]
    )
    preds_bal = _predict_with_thresholds(
        val_p_active, val_p_sharpen, best_bal_cfg["tau_active"], best_bal_cfg["tau_sharpen"]
    )

    metrics_f1 = eval_3class(y_val, preds_f1, val_probs, val_p_active)
    metrics_bal = eval_3class(y_val, preds_bal, val_probs, val_p_active)

    print(
        f"\n=== Improved 3-Class Dense Grid Results on Validation (186,240 patches, fit={fit_sec:.1f}s) ===\n"
        f"  [F1-tuned operating point]       bal_acc={metrics_f1['balanced_accuracy']:.4f} "
        f"macro_f1={metrics_f1['macro_f1']:.4f} auc_ovr={metrics_f1['roc_auc_ovr_macro']:.4f} "
        f"active_auc={metrics_f1['active_roc_auc']:.4f} active_pr_auc={metrics_f1['active_pr_auc']:.4f}\n"
        f"    per-class F1: keep={metrics_f1['per_class']['keep']['f1-score']:.4f}, "
        f"blur={metrics_f1['per_class']['blur']['f1-score']:.4f}, "
        f"sharpen={metrics_f1['per_class']['sharpen']['f1-score']:.4f}\n"
        f"  [BalAcc-tuned operating point]   bal_acc={metrics_bal['balanced_accuracy']:.4f} "
        f"macro_f1={metrics_bal['macro_f1']:.4f} auc_ovr={metrics_bal['roc_auc_ovr_macro']:.4f}\n"
        f"  [Stage-2 active blur vs sharpen] acc={stage2_metrics['accuracy']:.4f} "
        f"bal_acc={stage2_metrics['balanced_accuracy']:.4f} auc={stage2_metrics['roc_auc']:.4f}",
        flush=True,
    )

    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "stage1_models": s1_models,
            "stage2_models": s2_models,
            "thresholds_f1": best_f1_cfg,
            "thresholds_bal": best_bal_cfg,
            "feature_names": context_feature_names(),
        },
        models_dir / "improved_two_stage_ensemble.joblib",
    )

    out = {
        "n_features": int(x_train.shape[1]),
        "oof_thresholds_f1": best_f1_cfg,
        "oof_thresholds_bal": best_bal_cfg,
        "val_f1_operating_point": metrics_f1,
        "val_bal_operating_point": metrics_bal,
        "val_stage2_active_direction": stage2_metrics,
        "fit_seconds": round(fit_sec, 2),
    }
    dump_json(args.output_dir / "metrics_improved_3class.json", out)
    print(f"Saved improved ensemble & metrics -> {args.output_dir / 'metrics_improved_3class.json'}", flush=True)


if __name__ == "__main__":
    main()
