"""Train the expanded Algorithm A Zoo (non-MLP + CEM-aligned + multi-alpha sweep configs).

Trains and packages all non-MLP Algorithm A families on the exact 623 train / 194 val
W&B-aligned trajectory-supervision split (NEVER touching source-test labels):

  1. `gbdt_regression`       : LightGBM Huber regressor (baseline from server)
  2. `gbdt_rank`             : LightGBM LambdaRank (optimizing pairwise/NDCG ranking!)
  3. `gbdt_tail_weighted`    : LightGBM focused 4x on top-25% elite tail + invalid OOC hard negatives
  4. `gbdt_cem_safe_dualhead`: Dual-head LightGBM = PDMS regressor * P(valid)^1.5 - 0.35*(1 - P(valid))
                               specifically engineered to stop invalid trajectories entering CEM elites!
  5. `xgb_regression`        : XGBoost pseudo-Huber regressor (GPU hist when available)
  6. `xgb_rank`              : XGBoost `rank:ndcg` listwise/pairwise ranker
  7. `catboost_regression`   : CatBoost RMSE regressor (symmetric oblivious trees -> smoother CEM landscape!)
  8. `hgb_regression`        : Scikit-learn HistGradientBoostingRegressor
  9. Existing `neural` / `ensemble` checkpoints if already present under `runs/algorithm_a_20261225/`.

Outputs:
  - Per-model artifacts + validation diagnostics (BOTH legacy bank metrics AND 25 CEM-aligned metrics!)
  - `zoo_manifest.json`: Full candidate configs across an alpha sweep grid
    (`alpha in {0.1, 0.2, 0.35, 0.5, 0.75, 1.0}`) ready for parallel H100 E2E CEM evaluation!
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithm_a_data import RUN, dump


def _build_pca_and_features(tr: List[Dict[str, Any]], va: List[Dict[str, Any]], pca_path: Path):
    import joblib
    import numpy as np
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(20261226)
    if pca_path.is_file():
        pca = joblib.load(pca_path)
        global_pca, local_pca = pca["global_pca"], pca["local_pca"]
    else:
        global_pca = PCA(n_components=16, svd_solver="randomized", random_state=11)
        local_pca = PCA(n_components=24, svd_solver="randomized", random_state=11)
        global_pca.fit(np.stack([r["global_"].numpy() for r in tr]))
        sampled_local = np.concatenate(
            [r["local"][rng.choice(len(r["y"]), min(32, len(r["y"])), replace=False)].numpy().astype("float32") for r in tr]
        )
        local_pca.fit(sampled_local)
        pca_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"global_pca": global_pca, "local_pca": local_pca}, pca_path)

    def xfeatures(row: Dict[str, Any]) -> np.ndarray:
        glob = global_pca.transform(row["global_"].numpy()[None])[0]
        loc = local_pca.transform(row["local"].numpy().astype("float32"))
        return np.concatenate(
            [row["numeric"].numpy(), np.broadcast_to(glob, (len(loc), len(glob))), loc], axis=1
        ).astype("float32")

    xx, yy, yv_bin, ww, groups = [], [], [], [], []
    for row in tr:
        y = row["y"].numpy()
        comp = row["components"].numpy()
        orig = row["original"].numpy()
        is_valid = (comp[:, :4].prod(-1) == 1).astype(np.float32)
        n = len(y)
        ids = np.unique(
            np.r_[
                rng.choice(n, min(144, n), replace=False),
                np.flatnonzero(row["native"].numpy()),
                np.argsort(y)[-32:],
                np.argsort(y)[:24],
                np.argsort(orig)[-24:],
            ]
        )
        # Tail + invalid hard-negative sample weights (for CEM-aligned variants)
        orig_rank_pct = np.argsort(np.argsort(orig[ids])) / max(1, len(ids) - 1)
        tail_w = np.where(orig_rank_pct >= 0.75, 3.0, 1.0)
        # Hardest CEM traps: invalid candidates that baseline scored in top 35%
        hard_inv = (is_valid[ids] < 0.5) & (orig_rank_pct >= 0.65)
        tail_w = np.where(hard_inv, 6.0, tail_w)

        xx.append(xfeatures(row)[ids])
        yy.append(y[ids])
        yv_bin.append(is_valid[ids])
        ww.append(tail_w.astype("float32"))
        groups.append(len(ids))

    x_tr = np.concatenate(xx)
    y_tr = np.concatenate(yy)
    y_tr_valid = np.concatenate(yv_bin)
    w_tr_tail = np.concatenate(ww)

    x_va_list = [xfeatures(r) for r in va]
    x_va = np.concatenate(x_va_list)
    y_va = np.concatenate([r["y"].numpy() for r in va])
    y_va_valid = np.concatenate([(r["components"].numpy()[:, :4].prod(-1) == 1).astype("float32") for r in va])
    va_groups = [len(r["y"]) for r in va]
    return x_tr, y_tr, y_tr_valid, w_tr_tail, groups, x_va, y_va, y_va_valid, va_groups, x_va_list


def _evaluate_val_all_metrics(
    preds_va: Any,
    va: List[Dict[str, Any]],
    alphas: List[float],
) -> Dict[str, Dict[str, Any]]:
    import numpy as np
    import torch

    from src.cv_algorithms.cem_gap_metrics import compute_cem_aligned_bank_metrics
    from src.cv_algorithms.trajectory_reranker import calibrated_blend

    per_alpha: Dict[float, List[Dict[str, float]]] = {a: [] for a in alphas}
    offset = 0
    for row in va:
        n = len(row["y"])
        p = torch.from_numpy(np.asarray(preds_va[offset : offset + n], dtype="float32"))
        offset += n
        orig = row["original"]
        nat = row["native"]
        y_np = row["y"].numpy()
        c_np = row["components"].numpy()
        src = row["sources"]
        orig_np = orig.numpy()
        for a in alphas:
            blended = calibrated_blend(orig, p, orig[nat], p[nat], a).numpy()
            m = compute_cem_aligned_bank_metrics(
                scores_np=blended,
                oracle_np=y_np,
                comp_np=c_np,
                sources=src,
                clean_scores_np=orig_np,
            )
            per_alpha[a].append(m)

    summary: Dict[str, Dict[str, Any]] = {}
    for a, rows_m in per_alpha.items():
        keys = sorted({k for r in rows_m for k in r})
        agg = {
            k: float(np.nanmean([r[k] for r in rows_m if k in r]))
            for k in keys
        }
        summary[str(a)] = agg
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo-a-run", type=Path, default=RUN)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    out_dir = (args.output_dir or (args.algo_a_run / "zoo")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import joblib
    import lightgbm as lgb
    import numpy as np
    import torch
    from sklearn.ensemble import HistGradientBoostingRegressor

    from train_algorithm_a import load_data

    torch.set_num_threads(4)
    rows = load_data()
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    pca_path = args.algo_a_run / "gbdt_pca.joblib"
    (
        x_tr,
        y_tr,
        y_tr_valid,
        w_tr_tail,
        groups,
        x_va,
        y_va,
        y_va_valid,
        va_groups,
        _,
    ) = _build_pca_and_features(tr, va, pca_path)

    # Train shared safety classifier P(valid | x) for CEM-safe dual-head model
    print("[ZOO] Training LightGBM safety validity classifier P(valid | x)...", flush=True)
    safety_clf = lgb.LGBMClassifier(
        n_estimators=400,
        num_leaves=31,
        learning_rate=0.04,
        min_child_samples=60,
        reg_lambda=2.0,
        class_weight="balanced",
        n_jobs=args.n_jobs,
        random_state=11,
        verbosity=-1,
    )
    safety_clf.fit(
        x_tr,
        y_tr_valid.astype("int32"),
        eval_set=[(x_va, y_va_valid.astype("int32"))],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    safety_path = out_dir / "safety_valid_clf.joblib"
    joblib.dump(safety_clf, safety_path)
    p_va_valid = safety_clf.predict_proba(x_va)[:, 1].astype("float32")

    zoo_models: List[Dict[str, Any]] = []

    def register_model(
        name: str,
        kind: str,
        model_obj: Any,
        preds_va: np.ndarray,
        extra_cfg: Dict[str, Any] | None = None,
    ) -> None:
        mdir = out_dir / name
        mdir.mkdir(parents=True, exist_ok=True)
        mpath = mdir / "model.joblib"
        joblib.dump(model_obj, mpath)
        val_table = _evaluate_val_all_metrics(preds_va, va, args.alphas)
        dump(mdir / "val_metrics_by_alpha.json", val_table)
        # Pick two operating points per family: best legacy-ranking alpha AND best CEM-aligned alpha
        best_legacy_a = max(args.alphas, key=lambda a: val_table[str(a)].get("selected_oracle_pdms", -1e9))
        best_cem_a = max(args.alphas, key=lambda a: val_table[str(a)].get("safety_penalized_elite8_utility", -1e9))
        base_cfg = {
            "name": name,
            "kind": kind,
            "model_path": str(mpath),
            "pca_path": str(pca_path),
            "use_visual": True,
            "best_legacy_alpha": best_legacy_a,
            "best_cem_aligned_alpha": best_cem_a,
            "val_metrics_by_alpha": val_table,
            **(extra_cfg or {}),
        }
        dump(mdir / "model_info.json", base_cfg)
        zoo_models.append(base_cfg)
        print(
            f"[ZOO] {name}: best_legacy_alpha={best_legacy_a} "
            f"(bank_pdms={val_table[str(best_legacy_a)]['selected_oracle_pdms']:.2f}, "
            f"qual={val_table[str(best_legacy_a)]['quality_ooc_acc']*100:.2f}%, "
            f"elite8_inv={val_table[str(best_legacy_a)]['elite_top8_invalid_rate']*100:.2f}%) | "
            f"best_cem_alpha={best_cem_a}",
            flush=True,
        )

    lgb_base = dict(
        n_estimators=450,
        num_leaves=31,
        learning_rate=0.04,
        min_child_samples=80,
        reg_lambda=2.0,
        n_jobs=args.n_jobs,
        random_state=11,
        verbosity=-1,
        deterministic=True,
    )

    # 1. LightGBM Huber Regression
    print("[ZOO] 1/8 gbdt_regression...", flush=True)
    m_lgb_reg = lgb.LGBMRegressor(objective="huber", **lgb_base)
    m_lgb_reg.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    p_lgb_reg = m_lgb_reg.predict(x_va).astype("float32")
    register_model("gbdt_regression", "lightgbm", m_lgb_reg, p_lgb_reg)

    # 2. LightGBM LambdaRank (pure ranking-quality objective!)
    print("[ZOO] 2/8 gbdt_rank...", flush=True)
    m_lgb_rank = lgb.LGBMRanker(
        objective="lambdarank", label_gain=list(range(16)), lambdarank_truncation_level=10, **lgb_base
    )
    m_lgb_rank.fit(
        x_tr,
        np.clip((y_tr * 15).astype("int32"), 0, 15),
        group=groups,
        eval_set=[(x_va, np.clip((y_va * 15).astype("int32"), 0, 15))],
        eval_group=[va_groups],
        eval_at=[1, 5, 8],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    register_model("gbdt_rank", "lightgbm", m_lgb_rank, m_lgb_rank.predict(x_va).astype("float32"))

    # 3. LightGBM Tail+Invalid-Weighted Regression (CEM-aligned training weights!)
    print("[ZOO] 3/8 gbdt_tail_weighted...", flush=True)
    y_tr_safe = np.where(y_tr_valid > 0.5, y_tr, -0.35).astype("float32")
    y_va_safe = np.where(y_va_valid > 0.5, y_va, -0.35).astype("float32")
    m_lgb_tail = lgb.LGBMRegressor(objective="huber", **lgb_base)
    m_lgb_tail.fit(
        x_tr,
        y_tr_safe,
        sample_weight=w_tr_tail,
        eval_set=[(x_va, y_va_safe)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    p_lgb_tail = m_lgb_tail.predict(x_va).astype("float32")
    register_model("gbdt_tail_weighted", "lightgbm", m_lgb_tail, p_lgb_tail)

    # 4. CEM-Safe Dual-Head GBDT (PDMS * P(valid)^1.5 - 0.35*(1 - P(valid)) + batch std matching)
    print("[ZOO] 4/8 gbdt_cem_safe_dualhead...", flush=True)
    p_dual = p_lgb_reg * np.power(np.clip(p_va_valid, 1e-3, 1.0), 1.5) - 0.35 * (1.0 - p_va_valid)
    register_model(
        "gbdt_cem_safe_dualhead",
        "cem_safe_gbdt",
        m_lgb_reg,
        p_dual,
        extra_cfg={
            "safety_model_path": str(safety_path),
            "safety_power": 1.5,
            "invalid_penalty": 0.35,
            "match_batch_std": True,
        },
    )

    # 5. XGBoost Regression & Rank (optional if xgboost installed)
    try:
        import xgboost as xgb

        print("[ZOO] 5/8 xgb_regression...", flush=True)
        m_xgb_reg = xgb.XGBRegressor(
            n_estimators=450,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="reg:pseudohubererror",
            tree_method="hist",
            early_stopping_rounds=40,
            n_jobs=args.n_jobs,
            random_state=11,
        )
        m_xgb_reg.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)
        register_model("xgb_regression", "xgboost", m_xgb_reg, m_xgb_reg.predict(x_va).astype("float32"))

        print("[ZOO] 6/8 xgb_rank...", flush=True)
        m_xgb_rank = xgb.XGBRanker(
            n_estimators=450,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="rank:ndcg",
            tree_method="hist",
            early_stopping_rounds=40,
            n_jobs=args.n_jobs,
            random_state=11,
        )
        m_xgb_rank.fit(
            x_tr,
            np.clip((y_tr * 15).astype("int32"), 0, 15),
            group=groups,
            eval_set=[(x_va, np.clip((y_va * 15).astype("int32"), 0, 15))],
            eval_group=[va_groups],
            verbose=False,
        )
        register_model("xgb_rank", "xgboost", m_xgb_rank, m_xgb_rank.predict(x_va).astype("float32"))
    except Exception as exc:
        print(f"[ZOO] Skipping XGBoost variants: {exc}", flush=True)

    # 7. CatBoost Symmetric Trees Regression (smoother landscape for CEM!)
    try:
        from catboost import CatBoostRegressor

        print("[ZOO] 7/8 catboost_regression...", flush=True)
        m_cb = CatBoostRegressor(
            iterations=800,
            depth=6,
            learning_rate=0.05,
            l2_leaf_reg=4.0,
            loss_function="RMSE",
            random_seed=11,
            thread_count=args.n_jobs,
            verbose=0,
        )
        m_cb.fit(x_tr, y_tr, eval_set=(x_va, y_va), early_stopping_rounds=50, verbose=False)
        register_model("catboost_regression", "catboost", m_cb, m_cb.predict(x_va).astype("float32"))
    except Exception as exc:
        print(f"[ZOO] Skipping CatBoost variant: {exc}", flush=True)

    # 8. Scikit-learn HistGradientBoostingRegressor
    print("[ZOO] 8/8 hgb_regression...", flush=True)
    m_hgb = HistGradientBoostingRegressor(
        max_iter=300,
        max_leaf_nodes=31,
        learning_rate=0.05,
        min_samples_leaf=80,
        l2_regularization=2.0,
        early_stopping=True,
        random_state=11,
    )
    m_hgb.fit(x_tr, y_tr)
    register_model("hgb_regression", "sklearn_gbdt", m_hgb, m_hgb.predict(x_va).astype("float32"))

    # Build expanded E2E sweep candidate list:
    # - Full alpha sweep for gbdt_regression, gbdt_rank, gbdt_cem_safe_dualhead (Goodhart optimization curve!)
    # - Best-legacy & best-CEM operating points for all other zoo families
    # - Existing neural / ensemble checkpoints from server run if present
    sweep_candidates: List[Dict[str, Any]] = []
    full_sweep_families = {"gbdt_regression", "gbdt_rank", "gbdt_cem_safe_dualhead"}

    for m in zoo_models:
        alphas_for_m = (
            args.alphas
            if m["name"] in full_sweep_families
            else sorted({0.2, float(m["best_legacy_alpha"]), float(m["best_cem_aligned_alpha"])})
        )
        for a in alphas_for_m:
            tag = str(a).replace(".", "p")
            cfg = {
                k: v
                for k, v in m.items()
                if k not in ("val_metrics_by_alpha", "best_legacy_alpha", "best_cem_aligned_alpha")
            }
            cfg["name"] = f"{m['name']}_a{tag}"
            cfg["family"] = m["name"]
            cfg["alpha"] = float(a)
            sweep_candidates.append(cfg)

    # Auto-include existing neural/ensemble checkpoints if present under algo_a_run
    for existing_name in ("numeric_s11", "numeric_s23", "visual_s11", "visual_s23", "numeric_ensemble", "visual_ensemble"):
        sel_file = args.algo_a_run / existing_name / "selection.json"
        if sel_file.is_file():
            ecfg = json.loads(sel_file.read_text())
            ecfg["family"] = existing_name
            sweep_candidates.append(ecfg)

    manifest = {
        "train_scenes": len(tr),
        "val_scenes": len(va),
        "n_zoo_families": len(zoo_models),
        "n_e2e_sweep_candidates": len(sweep_candidates),
        "alphas": args.alphas,
        "candidates": sweep_candidates,
    }
    dump(out_dir / "zoo_manifest.json", manifest)
    print(f"[ZOO] Saved {len(sweep_candidates)} E2E sweep candidates to {out_dir / 'zoo_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
