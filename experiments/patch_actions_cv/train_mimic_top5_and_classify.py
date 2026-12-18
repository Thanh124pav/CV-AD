"""Mimic Decision-Making Top-5 Region Selection per scene, then classify blur/sharpen/keep on Top-5.

Stage 1 (Mimic Decision-Making Ranker — Non-MLP):
  Uses fused 194-dim (140 classical CV + 54 DINOv2 ViT-S/14 Reg4) features + Level-2 spatial/scene
  ranking GBDT to score all 960 patches/scene and pick the Top-5 non-overlapping patches per scene.
  Evaluates Precision@5, Recall@5, NDCG@5, Hit@5, and +/-1-cell relaxed Precision@5 on 194 val scenes.

Stage 2 (3-Class keep/blur/sharpen ONLY on Top-5 patches — Non-MLP):
  Trains LogisticRegression, HistGradientBoosting, ExtraTrees, RandomForest, and their ensemble on
  full 530-dim (140 CV + 6 DINOv2 saliency + 384 DINOv2 embedding) features.
  Evaluates BOTH:
    - Mode A: On ground-truth Top-5 `regions` (isolates 3-class classification quality on Top-5)
    - Mode B: End-to-End on Stage-1 predicted Top-5 patches (194 * 5 = 970 patches).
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
from scipy.ndimage import maximum_filter, uniform_filter
from sklearn.decomposition import IncrementalPCA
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

from src.cv_algorithms.context_features import add_spatial_context_features
from src.cv_algorithms.features import GRID_COLS, GRID_ROWS, PATCH_SIZE
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

PATCHES_PER_CAM = GRID_ROWS * GRID_COLS  # 240
PATCHES_PER_SCENE = 4 * PATCHES_PER_CAM  # 960
DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"


def load_region_masks(dataset_root: Path, split: str) -> Tuple[np.ndarray, List[int]]:
    """Return binary mask `(N_patches,)` of whether each grid patch belongs to `configurations.npz['regions']`."""
    rows = [
        json.loads(line)
        for line in (dataset_root / "manifests" / f"{split}.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r.get("quality_supervision_mask")]

    gx0 = np.tile(np.arange(GRID_COLS) * PATCH_SIZE, GRID_ROWS)
    gy0 = np.repeat(np.arange(GRID_ROWS) * PATCH_SIZE, GRID_COLS)
    gx1 = gx0 + PATCH_SIZE
    gy1 = gy0 + PATCH_SIZE
    g_area = float(PATCH_SIZE * PATCH_SIZE)

    region_mask = np.zeros(len(rows) * PATCHES_PER_SCENE, dtype=np.int64)
    region_counts: List[int] = []

    for s_idx, row in enumerate(rows):
        z = np.load(dataset_root / row["configurations"])
        regs = z["regions"]  # (K, 4): [cam_idx, x0, y0, size]
        region_counts.append(len(regs))
        base = s_idx * PATCHES_PER_SCENE
        for cam_idx, x0, y0, size in regs:
            x1, y1 = int(x0 + size), int(y0 + size)
            ix0, iy0 = np.maximum(gx0, int(x0)), np.maximum(gy0, int(y0))
            ix1, iy1 = np.minimum(gx1, x1), np.minimum(gy1, y1)
            frac = (np.maximum(0, ix1 - ix0) * np.maximum(0, iy1 - iy0)) / g_area
            # Pick best-matching grid cell (or any >=0.25 overlap)
            hits = np.where(frac >= 0.25)[0]
            if len(hits) == 0:
                hits = np.array([int(np.argmax(frac))])
            best_g = hits[int(np.argmax(frac[hits]))]
            region_mask[base + int(cam_idx) * PATCHES_PER_CAM + int(best_g)] = 1

    return region_mask, region_counts


def build_stage1_spatial_meta(p_reg: np.ndarray, x_base_rich: np.ndarray) -> np.ndarray:
    """Level-2 spatial & scene-relative meta-features for Top-5 region ranking."""
    n_scenes = len(p_reg) // PATCHES_PER_SCENE
    pmap = p_reg.reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    eps = 1e-6
    log_odds = np.log(np.clip(pmap, eps, 1.0 - eps) / np.clip(1.0 - pmap, eps, 1.0))

    mean3 = uniform_filter(pmap, size=(1, 1, 3, 3, 1), mode="constant")
    max3 = maximum_filter(pmap, size=(1, 1, 3, 3, 1), mode="constant")
    mean5 = uniform_filter(pmap, size=(1, 1, 5, 5, 1), mode="constant")
    max5 = maximum_filter(pmap, size=(1, 1, 5, 5, 1), mode="constant")
    diff3 = pmap - mean3

    pa = pmap[..., 0]
    pa_scene = pa.reshape(n_scenes, PATCHES_PER_SCENE)
    scene_max = pa_scene.max(axis=1, keepdims=True) + eps
    top5_mean = np.partition(pa_scene, -5, axis=1)[:, -5:].mean(axis=1, keepdims=True) + eps
    rel_max = (pa_scene / scene_max).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    rel_top5 = (pa_scene / top5_mean).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)

    order = np.argsort(-pa_scene, axis=1)
    ranks = np.empty_like(pa_scene, dtype=np.float32)
    ranks[np.arange(n_scenes)[:, None], order] = np.arange(PATCHES_PER_SCENE, dtype=np.float32)[None, :]
    inv_rank = (1.0 / (ranks + 1.0)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)
    norm_rank = (ranks / float(PATCHES_PER_SCENE)).reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, 1)

    keep_cols = [43, 44, 45, 46, 47, 48, 49, 50, 52, 68, 69]
    geom = x_base_rich[:, keep_cols].reshape(n_scenes, 4, GRID_ROWS, GRID_COLS, len(keep_cols))

    meta = np.concatenate(
        [pmap, log_odds, mean3, max3, mean5, max5, diff3, rel_max, rel_top5, inv_rank, norm_rank, geom],
        axis=-1,
    ).astype(np.float32)
    return meta.reshape(len(p_reg), -1)


def evaluate_top5_ranking(
    scores: np.ndarray,
    gt_region_mask: np.ndarray,
    k: int = 5,
) -> Tuple[dict, np.ndarray]:
    """Compute per-scene Precision@5, Recall@5, NDCG@5, Hit@5, and +/-1-cell relaxed Precision@5."""
    n_scenes = len(scores) // PATCHES_PER_SCENE
    s_grid = scores.reshape(n_scenes, PATCHES_PER_SCENE)
    y_grid = gt_region_mask.reshape(n_scenes, PATCHES_PER_SCENE)
    y_3d = gt_region_mask.reshape(n_scenes, 4, GRID_ROWS, GRID_COLS)
    # Dilated 3x3 mask for +/-1-cell relaxed localization check
    y_relaxed = maximum_filter(y_3d, size=(1, 1, 3, 3)).reshape(n_scenes, PATCHES_PER_SCENE)

    precs, recs, ndcgs, rel_precs = [], [], [], []
    hits_ge1, hits_ge2, hits_ge3 = 0, 0, 0
    top5_selected_mask = np.zeros_like(gt_region_mask, dtype=bool)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for i in range(n_scenes):
        top_idx = np.argsort(-s_grid[i])[:k]
        top5_selected_mask[i * PATCHES_PER_SCENE + top_idx] = True

        rels = y_grid[i, top_idx]
        n_pos = int(y_grid[i].sum())
        n_hit = int(rels.sum())
        precs.append(n_hit / float(k))
        recs.append(n_hit / float(max(1, n_pos)))
        rel_precs.append(float(y_relaxed[i, top_idx].sum()) / float(k))

        dcg = float(np.sum(rels * discounts))
        ideal_k = min(k, n_pos)
        idcg = float(np.sum(discounts[:ideal_k])) if ideal_k > 0 else 1.0
        ndcgs.append(dcg / idcg)

        if n_hit >= 1:
            hits_ge1 += 1
        if n_hit >= 2:
            hits_ge2 += 1
        if n_hit >= 3:
            hits_ge3 += 1

    metrics = {
        "n_scenes": n_scenes,
        "precision_at_5": float(np.mean(precs)),
        "recall_at_5": float(np.mean(recs)),
        "ndcg_at_5": float(np.mean(ndcgs)),
        "relaxed_3x3_precision_at_5": float(np.mean(rel_precs)),
        "hit_at_5_ge1": hits_ge1 / float(n_scenes),
        "hit_at_5_ge2": hits_ge2 / float(n_scenes),
        "hit_at_5_ge3": hits_ge3 / float(n_scenes),
        "mean_hits_per_scene": float(np.mean(precs) * k),
        "roc_auc": float(roc_auc_score(gt_region_mask, scores)),
        "pr_auc": float(average_precision_score(gt_region_mask, scores)),
    }
    return metrics, top5_selected_mask


def train_and_eval_stage2_3class(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va_oracle: np.ndarray,
    y_va_oracle: np.ndarray,
    x_va_pred: np.ndarray,
    y_va_pred: np.ndarray,
    seed: int = 42,
) -> dict:
    """Train non-MLP 3-class (keep/blur/sharpen) classifiers on Top-5 regions and evaluate Mode A & B."""
    lr_kwargs = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed, **lr_kwargs)),
        ]),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.03, min_samples_leaf=20,
            l2_regularization=8.0, class_weight="balanced", random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=400, max_depth=16, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=16, min_samples_leaf=5,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed,
        ),
    }

    def _summarize(y_true: np.ndarray, probs: np.ndarray) -> dict:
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
            "per_class": rep,
        }

    out: Dict[str, dict] = {"mode_a_oracle_top5": {}, "mode_b_predicted_top5": {}}
    probs_a_list, probs_b_list = [], []

    for name, clf in models.items():
        clf.fit(x_tr, y_tr)
        pa = clf.predict_proba(x_va_oracle)
        pb = clf.predict_proba(x_va_pred)
        probs_a_list.append(pa)
        probs_b_list.append(pb)
        out["mode_a_oracle_top5"][name] = _summarize(y_va_oracle, pa)
        out["mode_b_predicted_top5"][name] = _summarize(y_va_pred, pb)

    out["mode_a_oracle_top5"]["ensemble"] = _summarize(y_va_oracle, np.mean(probs_a_list, axis=0))
    out["mode_b_predicted_top5"]["ensemble"] = _summarize(y_va_pred, np.mean(probs_b_list, axis=0))
    return out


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
    print(
        f"Loaded Decision-Making region masks: train={int(reg_tr.sum())} patches "
        f"(avg {reg_tr.sum()/623:.2f}/scene), val={int(reg_va.sum())} patches (avg {reg_va.sum()/194:.2f}/scene)",
        flush=True,
    )

    # Fit 48-dim PCA on train DINOv2 embeddings (or load cached)
    ipca = IncrementalPCA(n_components=48)
    for s in range(0, len(emb_tr), 50_000):
        ipca.partial_fit(emb_tr[s : s + 50_000].astype(np.float32))
    tr_pca = np.concatenate([ipca.transform(emb_tr[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_tr), 50_000)])
    va_pca = np.concatenate([ipca.transform(emb_va[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_va), 50_000)])

    x_tr_cv = np.concatenate([add_spatial_context_features(x_tr_base), x_tr_rich], axis=1).astype(np.float32)
    x_va_cv = np.concatenate([add_spatial_context_features(x_va_base), x_va_rich], axis=1).astype(np.float32)
    x_tr_194 = np.concatenate([x_tr_cv, sal_tr, tr_pca], axis=1).astype(np.float32)
    x_va_194 = np.concatenate([x_va_cv, sal_va, va_pca], axis=1).astype(np.float32)
    x_tr_br = np.concatenate([x_tr_base, x_tr_rich], axis=1).astype(np.float32)
    x_va_br = np.concatenate([x_va_base, x_va_rich], axis=1).astype(np.float32)

    # =========================================================================
    # STAGE 1: Mimic Decision-Making Top-5 Region Ranker (L1 + L2 Spatial Stack)
    # =========================================================================
    print(f"\n=== Stage 1: Mimic Top-5 Decision-Making Regions ({args.folds}-Fold Scene-Grouped OOF) ===", flush=True)
    n_train_scenes = len(reg_tr) // PATCHES_PER_SCENE
    scene_groups = np.repeat(np.arange(n_train_scenes), PATCHES_PER_SCENE)
    gkf = GroupKFold(n_splits=args.folds)

    oof_p_reg = np.zeros(len(reg_tr), dtype=np.float64)
    val_p_reg_folds = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr_194, reg_tr, groups=scene_groups), 1):
        f_t0 = time.monotonic()
        m = HistGradientBoostingClassifier(
            max_iter=400, max_depth=8, learning_rate=0.04, min_samples_leaf=30,
            l2_regularization=3.0, random_state=args.seed + fold,
        )
        m.fit(x_tr_194[tr_idx], reg_tr[tr_idx])
        oof_p_reg[va_idx] = m.predict_proba(x_tr_194[va_idx])[:, 1]
        val_p_reg_folds.append(m.predict_proba(x_va_194)[:, 1])
        m_fold, _ = evaluate_top5_ranking(oof_p_reg[va_idx], reg_tr[va_idx], k=5)
        print(
            f"  Fold {fold}/{args.folds}: P@5={m_fold['precision_at_5']:.4f} "
            f"R@5={m_fold['recall_at_5']:.4f} NDCG@5={m_fold['ndcg_at_5']:.4f} "
            f"PR-AUC={m_fold['pr_auc']:.4f} ({time.monotonic()-f_t0:.1f}s)",
            flush=True,
        )

    val_p_l1 = np.mean(val_p_reg_folds, axis=0)
    s1_l1_metrics, _ = evaluate_top5_ranking(val_p_l1, reg_va, k=5)

    # Level-2 spatial stacking for Top-5 region ranking
    x_tr_l2 = build_stage1_spatial_meta(oof_p_reg, x_tr_br)
    x_va_l2 = build_stage1_spatial_meta(val_p_l1, x_va_br)
    val_p_l2_folds = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x_tr_l2, reg_tr, groups=scene_groups), 1):
        m2 = HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.03, min_samples_leaf=40,
            l2_regularization=8.0, random_state=args.seed + 200 + fold,
        )
        m2.fit(x_tr_l2[tr_idx], reg_tr[tr_idx])
        val_p_l2_folds.append(m2.predict_proba(x_va_l2)[:, 1])

    val_p_l2 = np.mean(val_p_l2_folds, axis=0)
    val_p_blend = 0.5 * val_p_l1 + 0.5 * val_p_l2

    s1_l2_metrics, _ = evaluate_top5_ranking(val_p_l2, reg_va, k=5)
    s1_blend_metrics, pred_top5_mask = evaluate_top5_ranking(val_p_blend, reg_va, k=5)

    print(
        f"\n[Stage-1 Mimic Top-5 Ranking on 194 Val Scenes]\n"
        f"  L1 only:  P@5={s1_l1_metrics['precision_at_5']:.4f} R@5={s1_l1_metrics['recall_at_5']:.4f} "
        f"NDCG@5={s1_l1_metrics['ndcg_at_5']:.4f} Relax3x3_P@5={s1_l1_metrics['relaxed_3x3_precision_at_5']:.4f} "
        f"Hit>=1={s1_l1_metrics['hit_at_5_ge1']:.3f} PR-AUC={s1_l1_metrics['pr_auc']:.4f}\n"
        f"  L2 stack: P@5={s1_l2_metrics['precision_at_5']:.4f} R@5={s1_l2_metrics['recall_at_5']:.4f} "
        f"NDCG@5={s1_l2_metrics['ndcg_at_5']:.4f} Relax3x3_P@5={s1_l2_metrics['relaxed_3x3_precision_at_5']:.4f}\n"
        f"  Blend:    P@5={s1_blend_metrics['precision_at_5']:.4f} R@5={s1_blend_metrics['recall_at_5']:.4f} "
        f"NDCG@5={s1_blend_metrics['ndcg_at_5']:.4f} Relax3x3_P@5={s1_blend_metrics['relaxed_3x3_precision_at_5']:.4f} "
        f"Hit>=1={s1_blend_metrics['hit_at_5_ge1']:.3f} Hit>=2={s1_blend_metrics['hit_at_5_ge2']:.3f} "
        f"Hit>=3={s1_blend_metrics['hit_at_5_ge3']:.3f} (avg {s1_blend_metrics['mean_hits_per_scene']:.2f}/5 hits)",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: 3-Class (keep / blur / sharpen) ONLY on Top-5 Patches (530-dim Full DINOv2 + CV)
    # =========================================================================
    tr_sel = reg_tr == 1
    va_oracle_sel = reg_va == 1
    va_pred_sel = pred_top5_mask

    x_tr_s2 = np.concatenate([x_tr_cv[tr_sel], sal_tr[tr_sel], emb_tr[tr_sel].astype(np.float32)], axis=1)
    y_tr_s2 = y_train[tr_sel]

    x_va_ora = np.concatenate([x_va_cv[va_oracle_sel], sal_va[va_oracle_sel], emb_va[va_oracle_sel].astype(np.float32)], axis=1)
    y_va_ora = y_val[va_oracle_sel]

    x_va_prd = np.concatenate([x_va_cv[va_pred_sel], sal_va[va_pred_sel], emb_va[va_pred_sel].astype(np.float32)], axis=1)
    y_va_prd = y_val[va_pred_sel]

    print(
        f"\n=== Stage 2: 3-Class (keep / blur / sharpen) ONLY on Top-5 Regions (530-dim CV + Full DINOv2) ===\n"
        f"  Train GT regions:     n={len(y_tr_s2)} counts [keep, blur, sharpen]={np.bincount(y_tr_s2, minlength=3).tolist()}\n"
        f"  Val Mode A (GT Top5): n={len(y_va_ora)} counts [keep, blur, sharpen]={np.bincount(y_va_ora, minlength=3).tolist()}\n"
        f"  Val Mode B (Pred T5): n={len(y_va_prd)} counts [keep, blur, sharpen]={np.bincount(y_va_prd, minlength=3).tolist()}",
        flush=True,
    )

    s2_results = train_and_eval_stage2_3class(
        x_tr_s2, y_tr_s2, x_va_ora, y_va_ora, x_va_prd, y_va_prd, seed=args.seed
    )

    for mode_key, label in [
        ("mode_a_oracle_top5", "Mode A: 3-Class on Ground-Truth Top-5 Regions"),
        ("mode_b_predicted_top5", "Mode B: End-to-End 3-Class on Mimicked Top-5 Regions (970 patches)"),
    ]:
        print(f"\n[{label}]", flush=True)
        for name, m in s2_results[mode_key].items():
            print(
                f"  [{name:22s}] macro_f1={m['macro_f1']:.4f} "
                f"keep_f1={m['keep_f1']:.4f} blur_f1={m['blur_f1']:.4f} sharpen_f1={m['sharpen_f1']:.4f} "
                f"bal_acc={m['balanced_accuracy']:.4f} auc_ovr={m['roc_auc_ovr_macro']:.4f}",
                flush=True,
            )

    out = {
        "stage1_l1_val": s1_l1_metrics,
        "stage1_l2_val": s1_l2_metrics,
        "stage1_blend_val": s1_blend_metrics,
        "stage2_3class": s2_results,
        "total_seconds": round(time.monotonic() - t0, 2),
    }
    dump_json(args.output_dir / "metrics_mimic_top5.json", out)
    print(f"\nSaved -> {args.output_dir / 'metrics_mimic_top5.json'}", flush=True)


if __name__ == "__main__":
    main()
