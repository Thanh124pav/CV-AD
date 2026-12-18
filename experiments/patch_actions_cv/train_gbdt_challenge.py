"""Kaggle-style GBDT Challenge Benchmark (XGBoost + LightGBM + CatBoost, strictly non-MLP):
  Stage 1: Learning-to-Rank (XGBoost rank:ndcg + LightGBM lambdarank + CatBoost) per scene (group=960)
           to mimic Top-5 Decision-Making `regions`.
  Stage 2: Multi-class (keep / blur / sharpen) ensemble (XGBoost + LightGBM + CatBoost) on 530-dim
           (140 classical CV + 390 DINOv2 ViT-S/14 Reg4) evaluated on GT Top-5 (Mode A) and
           Stage-1 Predicted Top-5 (Mode B).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool
import lightgbm as lgb
from sklearn.decomposition import IncrementalPCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.context_features import add_spatial_context_features
from src.cv_algorithms.features import GRID_COLS, GRID_ROWS
from experiments.patch_actions_cv.train_mimic_top5_and_classify import (
    evaluate_top5_ranking,
    load_region_masks,
)
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_SCENE = 4 * GRID_ROWS * GRID_COLS  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def _scene_zscore(scores: np.ndarray) -> np.ndarray:
    """Normalize ranking scores per scene so XGBRanker / LGBMRanker / CatBoost blend cleanly."""
    s = scores.reshape(-1, PATCHES_PER_SCENE)
    mu = s.mean(axis=1, keepdims=True)
    sd = s.std(axis=1, keepdims=True) + 1e-6
    return ((s - mu) / sd).reshape(-1)


def _eval_3class(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = probs.argmax(axis=1)
    rep = classification_report(
        y_true, preds, target_names=["keep", "blur", "sharpen"], output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro", zero_division=0)),
        "roc_auc_ovr_macro": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        "keep_f1": float(rep["keep"]["f1-score"]),
        "blur_f1": float(rep["blur"]["f1-score"]),
        "sharpen_f1": float(rep["sharpen"]["f1-score"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, y_train = d["x_train"], d["y_train"]
        x_va_base, y_val = d["x_val"], d["y_val"]
    with np.load(args.output_dir / "rich_cv_features_cache.npz") as d:
        x_tr_rich, x_va_rich = d["x_train_rich"], d["x_val_rich"]
    with np.load(args.output_dir / "dinov2_patch_embeddings_cache.npz") as d:
        emb_tr, sal_tr, emb_va, sal_va = d["emb_train"], d["sal_train"], d["emb_val"], d["sal_val"]

    reg_tr, _ = load_region_masks(args.dataset_dir, "train")
    reg_va, _ = load_region_masks(args.dataset_dir, "val")

    # 48-dim PCA on train DINOv2 embeddings
    ipca = IncrementalPCA(n_components=48)
    for s in range(0, len(emb_tr), 50_000):
        ipca.partial_fit(emb_tr[s : s + 50_000].astype(np.float32))
    tr_pca = np.concatenate([ipca.transform(emb_tr[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_tr), 50_000)])
    va_pca = np.concatenate([ipca.transform(emb_va[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_va), 50_000)])

    x_tr_cv = np.concatenate([add_spatial_context_features(x_tr_base), x_tr_rich], axis=1).astype(np.float32)
    x_va_cv = np.concatenate([add_spatial_context_features(x_va_base), x_va_rich], axis=1).astype(np.float32)
    x_tr_194 = np.concatenate([x_tr_cv, sal_tr, tr_pca], axis=1).astype(np.float32)
    x_va_194 = np.concatenate([x_va_cv, sal_va, va_pca], axis=1).astype(np.float32)

    # =========================================================================
    # STAGE 1: Learning-to-Rank Challenge (XGBRanker + LGBMRanker + CatBoostRanker)
    # =========================================================================
    print(f"=== Stage 1: Learning-to-Rank Top-5 Challenge ({args.folds}-Fold Scene-Grouped) ===", flush=True)
    n_train_scenes = len(reg_tr) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)
    gkf = GroupKFold(n_splits=args.folds)

    val_preds_xgb, val_preds_lgb, val_preds_cat = [], [], []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr_194, reg_tr, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        n_tr_sc = len(tr_idx) // PATCHES_PER_SCENE
        n_va_sc = len(va_idx) // PATCHES_PER_SCENE
        tr_grp_sizes = [PATCHES_PER_SCENE] * n_tr_sc
        va_grp_sizes = [PATCHES_PER_SCENE] * n_va_sc

        # 1. XGBoost LambdaMART (rank:ndcg)
        m_xgb = xgb.XGBRanker(
            objective="rank:ndcg",
            eval_metric="ndcg@5",
            tree_method="hist",
            n_estimators=450,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.5,
            reg_lambda=5.0,
            min_child_weight=20,
            n_jobs=-1,
            random_state=args.seed + fold,
            early_stopping_rounds=40,
        )
        m_xgb.fit(
            x_tr_194[tr_idx],
            reg_tr[tr_idx],
            group=tr_grp_sizes,
            eval_set=[(x_tr_194[va_idx], reg_tr[va_idx])],
            eval_group=[va_grp_sizes],
            verbose=False,
        )
        p_xgb_va = m_xgb.predict(x_va_194)
        val_preds_xgb.append(_scene_zscore(p_xgb_va))

        # 2. LightGBM LambdaRank
        m_lgb = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            eval_at=[5],
            n_estimators=450,
            num_leaves=48,
            learning_rate=0.04,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            min_child_samples=30,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=args.seed + fold,
            verbosity=-1,
        )
        m_lgb.fit(
            x_tr_194[tr_idx],
            reg_tr[tr_idx],
            group=tr_grp_sizes,
            eval_set=[(x_tr_194[va_idx], reg_tr[va_idx])],
            eval_group=[va_grp_sizes],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_lgb_va = m_lgb.predict(x_va_194)
        val_preds_lgb.append(_scene_zscore(p_lgb_va))

        # 3. CatBoost YetiRank (oblivious trees)
        tr_qids = np.repeat(np.arange(n_tr_sc), PATCHES_PER_SCENE)
        va_qids = np.repeat(np.arange(n_va_sc), PATCHES_PER_SCENE)
        m_cat = CatBoostRanker(
            loss_function="YetiRank",
            eval_metric="NDCG:top=5",
            iterations=450,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=6.0,
            random_seed=args.seed + fold,
            thread_count=-1,
            verbose=0,
        )
        m_cat.fit(
            Pool(x_tr_194[tr_idx], reg_tr[tr_idx], group_id=tr_qids),
            eval_set=Pool(x_tr_194[va_idx], reg_tr[va_idx], group_id=va_qids),
            early_stopping_rounds=40,
            verbose=False,
        )
        p_cat_va = m_cat.predict(x_va_194)
        val_preds_cat.append(_scene_zscore(p_cat_va))

        print(f"  Fold {fold}/{args.folds} done ({time.monotonic() - f_t0:.1f}s)", flush=True)

    s_xgb = np.mean(val_preds_xgb, axis=0)
    s_lgb = np.mean(val_preds_lgb, axis=0)
    s_cat = np.mean(val_preds_cat, axis=0)
    s_ens = (s_xgb + s_lgb + s_cat) / 3.0

    stage1_res: Dict[str, dict] = {}
    for name, sc in [
        ("xgboost_rank_ndcg", s_xgb),
        ("lightgbm_lambdarank", s_lgb),
        ("catboost_yetirank", s_cat),
        ("rank_ensemble_3gbdt", s_ens),
    ]:
        m, mask = evaluate_top5_ranking(sc, reg_va, k=5)
        stage1_res[name] = m
        if name == "rank_ensemble_3gbdt":
            pred_top5_mask = mask
        print(
            f"  [S1 {name:20s}] P@5={m['precision_at_5']:.4f} R@5={m['recall_at_5']:.4f} "
            f"NDCG@5={m['ndcg_at_5']:.4f} Relax3x3_P@5={m['relaxed_3x3_precision_at_5']:.4f} "
            f"Hit>=1={m['hit_at_5_ge1']:.3f} Hit>=2={m['hit_at_5_ge2']:.3f} PR-AUC={m['pr_auc']:.4f}",
            flush=True,
        )

    # =========================================================================
    # STAGE 2: 3-Class (keep / blur / sharpen) on Top-5 with XGB + LGBM + CatBoost
    # =========================================================================
    print("\n=== Stage 2: 3-Class (keep / blur / sharpen) Challenge (XGBoost + LightGBM + CatBoost) ===", flush=True)
    tr_sel = reg_tr == 1
    va_ora_sel = reg_va == 1
    va_prd_sel = pred_top5_mask

    x_tr_s2 = np.concatenate([x_tr_cv[tr_sel], sal_tr[tr_sel], emb_tr[tr_sel].astype(np.float32)], axis=1)
    y_tr_s2 = y_train[tr_sel]
    x_va_ora = np.concatenate([x_va_cv[va_ora_sel], sal_va[va_ora_sel], emb_va[va_ora_sel].astype(np.float32)], axis=1)
    y_va_ora = y_val[va_ora_sel]
    x_va_prd = np.concatenate([x_va_cv[va_prd_sel], sal_va[va_prd_sel], emb_va[va_prd_sel].astype(np.float32)], axis=1)
    y_va_prd = y_val[va_prd_sel]

    # Balanced sample weights for 3 classes
    cls_counts = np.bincount(y_tr_s2, minlength=3).astype(np.float64)
    cls_w = len(y_tr_s2) / (3.0 * np.maximum(1.0, cls_counts))
    sw_tr = cls_w[y_tr_s2]

    # 1. XGBoost Multi-Class
    clf_xgb = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_estimators=400,
        max_depth=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.35,
        reg_lambda=8.0,
        reg_alpha=1.0,
        min_child_weight=10,
        n_jobs=-1,
        random_state=args.seed,
    )
    clf_xgb.fit(x_tr_s2, y_tr_s2, sample_weight=sw_tr)

    # 2. LightGBM Multi-Class
    clf_lgb = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=400,
        num_leaves=24,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.35,
        min_child_samples=25,
        reg_lambda=8.0,
        reg_alpha=1.0,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
        verbosity=-1,
    )
    clf_lgb.fit(x_tr_s2, y_tr_s2)

    # 3. CatBoost Multi-Class
    clf_cat = CatBoostClassifier(
        loss_function="MultiClass",
        auto_class_weights="Balanced",
        iterations=500,
        depth=5,
        learning_rate=0.03,
        l2_leaf_reg=10.0,
        random_seed=args.seed,
        thread_count=-1,
        verbose=0,
    )
    clf_cat.fit(x_tr_s2, y_tr_s2)

    s2_res: Dict[str, dict] = {"mode_a_oracle_top5": {}, "mode_b_predicted_top5": {}}
    pa_list, pb_list = [], []
    for name, clf in [("xgboost", clf_xgb), ("lightgbm", clf_lgb), ("catboost", clf_cat)]:
        pa = clf.predict_proba(x_va_ora)
        pb = clf.predict_proba(x_va_prd)
        pa_list.append(pa)
        pb_list.append(pb)
        s2_res["mode_a_oracle_top5"][name] = _eval_3class(y_va_ora, pa)
        s2_res["mode_b_predicted_top5"][name] = _eval_3class(y_va_prd, pb)

    s2_res["mode_a_oracle_top5"]["ensemble_3gbdt"] = _eval_3class(y_va_ora, np.mean(pa_list, axis=0))
    s2_res["mode_b_predicted_top5"]["ensemble_3gbdt"] = _eval_3class(y_va_prd, np.mean(pb_list, axis=0))

    for mode_key, title in [
        ("mode_a_oracle_top5", "Mode A: 3-Class on Ground-Truth Top-5 Regions"),
        ("mode_b_predicted_top5", "Mode B: End-to-End 3-Class on Challenge-Ranked Top-5 (970 patches)"),
    ]:
        print(f"\n[{title}]", flush=True)
        for name, m in s2_res[mode_key].items():
            print(
                f"  [{name:16s}] macro_f1={m['macro_f1']:.4f} keep_f1={m['keep_f1']:.4f} "
                f"blur_f1={m['blur_f1']:.4f} sharpen_f1={m['sharpen_f1']:.4f} "
                f"bal_acc={m['balanced_accuracy']:.4f} auc_ovr={m['roc_auc_ovr_macro']:.4f}",
                flush=True,
            )

    out = {
        "stage1_ltr_val": stage1_res,
        "stage2_3class_val": s2_res,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    dump_json(args.output_dir / "metrics_gbdt_challenge.json", out)
    print(f"\nSaved -> {args.output_dir / 'metrics_gbdt_challenge.json'}", flush=True)


if __name__ == "__main__":
    main()
