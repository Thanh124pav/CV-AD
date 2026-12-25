"""End-to-End GPU training & evaluation of DrivoR-Reaction-Aware Algorithm A Rerankers.

For each scene, generates a compact pool of K=25 diverse CV/ISP visual interventions
(identity, global & corridor blur/sharpen, exposure, gamma, contrast, desaturation, tone
mapping, white balance), evaluates frozen DrivoR on each candidate to collect strictly
inference-time DrivoR reaction features (score deltas, top-1/top-2 margin, risk/quality
logits, quantiles, top-8 spread — zero oracle at test time), and trains non-MLP rerankers
(HistGradientBoosting, LightGBM, CatBoost) targeting a joint E2E objective:
    utility = delta_quality_ooc_pp - 1.5 * delta_top1_regret_pdms - 2.0 * delta_invalid_pp

Logs Clean Baseline, Oracle Pool Upper Bound, and every Reranker's E2E metrics (ranking
quality + top-1 selection + regret + safety guards + bootstrap CIs) to W&B and saves
standardized `e2e_result.json` files for the unified Algorithm A leaderboard.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.adaptive_isp.isp_modules import (
    apply_contrast,
    apply_desaturation,
    apply_exposure,
    apply_gamma,
    apply_saturation,
    apply_sharpen_blur,
    apply_white_balance,
)
from src.cv_algorithms.e2e_metrics import (
    aggregate_e2e_rows,
    compute_scene_e2e_metrics,
    flatten_e2e_for_wandb,
    init_wandb_run,
)
from src.utils.io import dump_json
from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths

add_experiment_paths(PROJECT_ROOT)

from build_bank import corridor_weights, image_input, load_model

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
SCORER_KEYS = ("no_at_fault_collision", "drivable_area_compliance", "driving_direction_compliance", "ego_progress", "time_to_collision_within_bound", "history_comfort")


def _gaussian_blur_4cam(rgb_4cam: torch.Tensor, sigma: float = 3.0) -> torch.Tensor:
    """Separable 2D Gaussian blur over `(1, 4, 3, H, W)` RGB tensor."""
    k = int(2 * round(3 * sigma) + 1)
    x = torch.arange(k, device=rgb_4cam.device, dtype=rgb_4cam.dtype) - k // 2
    g1 = torch.exp(-0.5 * (x / sigma) ** 2)
    g1 = g1 / g1.sum()
    flat = rgb_4cam[0]  # (4, 3, H, W)
    kh = g1.view(1, 1, 1, k).repeat(3, 1, 1, 1)
    kv = g1.view(1, 1, k, 1).repeat(3, 1, 1, 1)
    out = F.conv2d(F.pad(flat, (k // 2, k // 2, 0, 0), mode="reflect"), kh, groups=3)
    out = F.conv2d(F.pad(out, (0, 0, k // 2, k // 2), mode="reflect"), kv, groups=3)
    return out.unsqueeze(0)


def generate_candidate_visual_edits(
    rgb_4cam: torch.Tensor,
    corridor_mask_4cam: torch.Tensor,
) -> List[Tuple[str, np.ndarray, torch.Tensor]]:
    """Build K=23 diverse, strictly inference-time CV/ISP candidate edits for a scene.

    Returns list of `(edit_name, action_code_vec, edited_rgb_4cam)`.
    """
    b, n_cam, ch, h, w = rgb_4cam.shape
    flat = rgb_4cam.reshape(b * n_cam, ch, h, w)
    blur3 = _gaussian_blur_4cam(rgb_4cam, sigma=3.0)
    mask = corridor_mask_4cam.view(1, n_cam, 1, h, w)
    inv_mask = 1.0 - mask

    def _p(val: float, dim: int = 1) -> torch.Tensor:
        return torch.full((b * n_cam, dim), val, device=rgb_4cam.device, dtype=rgb_4cam.dtype)

    cands: List[Tuple[str, List[float], torch.Tensor]] = [
        ("identity", [0, 0, 0, 0, 0, 0, 0], rgb_4cam),
        # Corridor-focused blur/sharpen (Proposal 1 + Relative Blur)
        ("corridor_sharpen_0.5", [1, 0.5, 0, 0, 0, 0, 0], (rgb_4cam + 0.5 * mask * (rgb_4cam - blur3)).clamp(0, 1)),
        ("corridor_sharpen_1.0", [1, 1.0, 0, 0, 0, 0, 0], (rgb_4cam + 1.0 * mask * (rgb_4cam - blur3)).clamp(0, 1)),
        ("corridor_blur_0.5", [1, -0.5, 0, 0, 0, 0, 0], (rgb_4cam - 0.5 * mask * (rgb_4cam - blur3)).clamp(0, 1)),
        ("bg_blur_0.5", [2, -0.5, 0, 0, 0, 0, 0], (rgb_4cam - 0.5 * inv_mask * (rgb_4cam - blur3)).clamp(0, 1)),
        ("bg_blur_1.0", [2, -1.0, 0, 0, 0, 0, 0], (rgb_4cam - 1.0 * inv_mask * (rgb_4cam - blur3)).clamp(0, 1)),
        ("rel_blur_sharp", [2, 0.5, -0.5, 0, 0, 0, 0], (rgb_4cam + (0.5 * mask - 0.5 * inv_mask) * (rgb_4cam - blur3)).clamp(0, 1)),
        # AdaptiveISP RGB-domain CV modules
        ("global_sharpen_1.5", [3, 1.5, 0, 0, 0, 0, 0], apply_sharpen_blur(flat, _p(1.5)).view(b, n_cam, ch, h, w)),
        ("global_sharpen_2.0", [3, 2.0, 0, 0, 0, 0, 0], apply_sharpen_blur(flat, _p(2.0)).view(b, n_cam, ch, h, w)),
        ("global_blur_0.5", [3, 0.5, 0, 0, 0, 0, 0], apply_sharpen_blur(flat, _p(0.5)).view(b, n_cam, ch, h, w)),
        ("exposure_up_0.4", [4, 0.4, 0, 0, 0, 0, 0], apply_exposure(flat, _p(0.4)).view(b, n_cam, ch, h, w)),
        ("exposure_down_0.4", [4, -0.4, 0, 0, 0, 0, 0], apply_exposure(flat, _p(-0.4)).view(b, n_cam, ch, h, w)),
        ("gamma_bright", [5, -0.35, 0, 0, 0, 0, 0], apply_gamma(flat, _p(-0.35)).view(b, n_cam, ch, h, w)),
        ("gamma_dark", [5, 0.35, 0, 0, 0, 0, 0], apply_gamma(flat, _p(0.35)).view(b, n_cam, ch, h, w)),
        ("contrast_up_0.4", [6, 0.4, 0, 0, 0, 0, 0], apply_contrast(flat, _p(0.4)).view(b, n_cam, ch, h, w)),
        ("contrast_up_0.8", [6, 0.8, 0, 0, 0, 0, 0], apply_contrast(flat, _p(0.8)).view(b, n_cam, ch, h, w)),
        ("contrast_down_0.4", [6, -0.4, 0, 0, 0, 0, 0], apply_contrast(flat, _p(-0.4)).view(b, n_cam, ch, h, w)),
        ("desat_0.5", [7, 0.5, 0, 0, 0, 0, 0], apply_desaturation(flat, _p(0.5)).view(b, n_cam, ch, h, w)),
        ("desat_1.0", [7, 1.0, 0, 0, 0, 0, 0], apply_desaturation(flat, _p(1.0)).view(b, n_cam, ch, h, w)),
        ("sat_0.5", [8, 0.5, 0, 0, 0, 0, 0], apply_saturation(flat, _p(0.5)).view(b, n_cam, ch, h, w)),
        ("wb_warm", [9, 0.15, 0.0, -0.15, 0, 0, 0], apply_white_balance(flat, torch.tensor([[0.15, 0.0, -0.15]], device=rgb_4cam.device).repeat(b * n_cam, 1)).view(b, n_cam, ch, h, w)),
        ("wb_cool", [9, -0.15, 0.0, 0.15, 0, 0, 0], apply_white_balance(flat, torch.tensor([[-0.15, 0.0, 0.15]], device=rgb_4cam.device).repeat(b * n_cam, 1)).view(b, n_cam, ch, h, w)),
        # AdaptiveISP winning multi-stage combo (Desaturation + Contrast + Sharpen)
        ("combo_desat_contrast_sharp", [10, 0.5, 0.4, 1.5, 0, 0, 0], apply_sharpen_blur(apply_contrast(apply_desaturation(flat, _p(0.5)), _p(0.4)), _p(1.5)).view(b, n_cam, ch, h, w)),
    ]
    return [(name, np.array(code, dtype=np.float32), img) for name, code, img in cands]


def extract_reaction_features(
    scores_all: np.ndarray,
    logits_all: np.ndarray,
    action_codes: np.ndarray,
    img_stats: np.ndarray,
) -> np.ndarray:
    """Strictly inference-time DrivoR reaction features `(K, F)` for all K candidate edits in a scene.

    Zero oracle labels used! Captures clean-to-edited score deltas, top-1/top-2 margins,
    top-8 spread, risk/quality sub-head probabilities, and edit-code descriptors.
    """
    s0 = scores_all[0]  # clean scores (N_cand,)
    top8 = np.argsort(-s0)[:8]
    p_all = 1.0 / (1.0 + np.exp(-np.clip(logits_all, -20.0, 20.0)))  # (K, N_cand, 6)
    p0 = p_all[0]

    feats = []
    for k in range(len(scores_all)):
        sk = scores_all[k]
        pk = p_all[k]
        ds = sk - s0
        ds_top8 = ds[top8]
        ds_top8_c = ds_top8 - ds_top8.mean()

        s_sorted = np.sort(sk)[::-1]
        margin12 = float(s_sorted[0] - s_sorted[1])
        margin18 = float(s_sorted[0] - s_sorted[7])
        top1_k = int(np.argmax(sk))
        top1_0 = int(np.argmax(s0))
        flipped = float(top1_k != top1_0)

        # Risk (first 3 heads: NC, DAC, DDC) & quality (last 3 heads) at selected top-1 and top-8
        p_top1 = pk[top1_k]
        p_top1_delta = pk[top1_k] - p0[top1_0]
        p_mean = pk.mean(axis=0)
        p_top8_mean = pk[top8].mean(axis=0)
        p_top8_delta = p_top8_mean - p0[top8].mean(axis=0)

        f = np.concatenate([
            action_codes[k],
            img_stats[k],
            np.quantile(sk, [0.0, 0.1, 0.5, 0.9, 1.0]),
            np.quantile(ds, [0.0, 0.1, 0.5, 0.9, 1.0]),
            np.array([
                float(sk.mean()), float(sk.std()),
                float(ds.mean()), float(ds.std()),
                float(np.sqrt(np.mean(ds_top8_c ** 2))),
                float(ds_top8_c.max()), float(ds_top8_c.min()),
                margin12, margin18, flipped,
                float(sk[top1_k] - s0[top1_0]),
            ], dtype=np.float32),
            p_top1, p_top1_delta, p_mean, p_top8_mean, p_top8_delta,
        ]).astype(np.float32)
        feats.append(f)
    return np.stack(feats, axis=0)


@torch.inference_mode()
def collect_scene_reactions(
    entries: List[dict],
    run_dir: Path,
    model: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> List[dict]:
    """Run frozen DrivoR over all K candidate visual edits for every scene in `entries`."""
    captured: Dict[str, torch.Tensor] = {}
    hook = model.scorer.register_forward_hook(lambda m, a, x: captured.update(x[0]))
    records: List[dict] = []

    try:
        for idx, entry in enumerate(entries):
            token = entry["token"]
            bank = np.load(run_dir / "candidate_bank" / f"{token}.npz")
            oracle_npz = np.load(run_dir / "metrics" / f"{token}_oracle.npz")
            norm_img, ks, rts = image_input(entry)
            rgb = (norm_img * std + mean).clamp(0.0, 1.0)
            tr = torch.from_numpy(bank["trajectories"]).float().cuda()[None]
            ego = torch.from_numpy(bank["ego"][-1]).float().cuda()[None]
            et = model.hist_encoding(ego)[:, None]

            # Corridor mask derived strictly from frozen native proposals (no oracle!)
            w_corr = corridor_weights(torch.from_numpy(bank["native"]).cuda(), ks, rts).sum(0)  # (4, 12, 21)
            mask_small = (w_corr > 0).float().unsqueeze(0)  # (1, 4, 12, 21)
            corr_mask = F.interpolate(mask_small, size=(672, 1148), mode="bilinear", align_corners=False)[0]

            cands = generate_candidate_visual_edits(rgb, corr_mask)
            scores_list, logits_list, codes_list, stats_list, names_list, ms_list = [], [], [], [], [], []

            t_all = time.perf_counter()
            for name, code, ed_rgb in cands:
                captured.clear()
                ed_norm = (ed_rgb - mean) / std
                memory = model.image_backbone(ed_norm, model.scene_embeds.repeat(1, 1, 1, 1))
                sc = model._score_trajectories(tr, memory, et)[0]
                co = torch.stack([captured[k][0] for k in SCORER_KEYS], dim=-1)
                scores_list.append(sc.cpu().numpy())
                logits_list.append(co.cpu().numpy())
                codes_list.append(code)
                stats_list.append(np.array([float(ed_rgb.mean()), float(ed_rgb.std())], dtype=np.float32))
                names_list.append(name)
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t_all) * 1000.0

            scores_arr = np.stack(scores_list, axis=0)
            logits_arr = np.stack(logits_list, axis=0)
            x_feat = extract_reaction_features(scores_arr, logits_arr, np.stack(codes_list), np.stack(stats_list))

            # Precompute per-candidate E2E metrics against oracle for training targets & evaluation
            clean_m = compute_scene_e2e_metrics(
                scores_arr[0], oracle_npz["oracle"], oracle_npz["components"], bank["sources"],
                inference_ms=total_ms / len(cands),
            )
            cand_metrics = []
            utilities = []
            for k in range(len(cands)):
                mk = compute_scene_e2e_metrics(
                    scores_arr[k], oracle_npz["oracle"], oracle_npz["components"], bank["sources"],
                    clean_scores_np=scores_arr[0], inference_ms=total_ms,
                )
                cand_metrics.append(mk)
                dq = (mk["quality_ooc_acc"] - clean_m["quality_ooc_acc"]) * 100.0
                dreg = mk["top1_regret_pdms"] - clean_m["top1_regret_pdms"]
                dinv = (mk["top1_invalid_rate"] - clean_m["top1_invalid_rate"]) * 100.0
                dnat = (mk["native_acc"] - clean_m["native_acc"]) * 100.0
                if not np.isfinite(dq):
                    dq = 0.0
                util = dq - 1.5 * dreg - 2.0 * max(0.0, dinv) - 0.5 * max(0.0, -dnat - 0.5)
                utilities.append(float(util))

            records.append({
                "token": token,
                "log": entry["log"],
                "split": entry["split"],
                "names": names_list,
                "x": x_feat,
                "utilities": np.array(utilities, dtype=np.float32),
                "clean_metric": clean_m,
                "cand_metrics": cand_metrics,
            })
            if (idx + 1) % 25 == 0 or (idx + 1) == len(entries):
                print(f"  Collected DrivoR reactions: {idx + 1}/{len(entries)} scenes", flush=True)
    finally:
        hook.remove()
    return records


def evaluate_reranker_predictions(records: List[dict], chosen_indices: List[int]) -> dict:
    clean_rows = [r["clean_metric"] for r in records]
    method_rows = [r["cand_metrics"][i] for r, i in zip(records, chosen_indices)]
    logs = [r["log"] for r in records]
    agg = aggregate_e2e_rows(method_rows, clean_rows, logs)
    edit_counts: Dict[str, int] = {}
    for r, i in zip(records, chosen_indices):
        nm = r["names"][i]
        edit_counts[nm] = edit_counts.get(nm, 0) + 1
    agg["selected_edit_counts"] = dict(sorted(edit_counts.items(), key=lambda kv: -kv[1]))
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=SHARED_BANK_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/cv_deep_20261209/algo_a_e2e_rerankers")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cv-ad-visual-interactions"))
    parser.add_argument("--wandb-group", default="algo_a_e2e_benchmark")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    print("Loading frozen DrivoR backbone for E2E reaction reranker benchmark...", flush=True)
    drivor = load_model().eval().requires_grad_(False)
    scenes = json.loads((PROJECT_ROOT / "data/manifest.json").read_text())["scenes"]
    train_e = [e for e in scenes if e["split"] == "train"]
    val_e = [e for e in scenes if e["split"] == "val"]
    test_e = [e for e in scenes if e["split"] == "test"]
    if args.smoke:
        train_e, val_e, test_e = train_e[:3], val_e[:2], test_e[:2]

    tr_recs = collect_scene_reactions(train_e, args.run_dir, drivor, mean, std)
    va_recs = collect_scene_reactions(val_e, args.run_dir, drivor, mean, std)
    te_recs = collect_scene_reactions(test_e, args.run_dir, drivor, mean, std)

    x_tr = np.concatenate([r["x"] for r in tr_recs], axis=0)
    y_tr = np.concatenate([r["utilities"] for r in tr_recs], axis=0)

    # Build candidate non-MLP models (HGB always available; LightGBM/CatBoost if installed on server)
    models: Dict[str, object] = {
        "drivor_reranker_hgb": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=300, max_depth=5, learning_rate=0.04,
            min_samples_leaf=20, l2_regularization=5.0, random_state=args.seed,
        ),
    }
    try:
        import lightgbm as lgb
        models["drivor_reranker_lgbm"] = lgb.LGBMRegressor(
            objective="huber", n_estimators=300, num_leaves=24, max_depth=5,
            learning_rate=0.04, subsample=0.8, colsample_bytree=0.7,
            min_child_samples=20, reg_lambda=5.0, random_state=args.seed, verbosity=-1,
        )
    except Exception:
        pass
    try:
        from catboost import CatBoostRegressor
        models["drivor_reranker_catboost"] = CatBoostRegressor(
            loss_function="MAE", iterations=400, depth=5, learning_rate=0.04,
            l2_leaf_reg=8.0, random_seed=args.seed, verbose=0,
        )
    except Exception:
        pass

    # 1. Save Clean Baseline & Oracle Pool Upper Bound
    val_clean_agg = evaluate_reranker_predictions(va_recs, [0] * len(va_recs))
    test_clean_agg = evaluate_reranker_predictions(te_recs, [0] * len(te_recs))
    val_oracle_agg = evaluate_reranker_predictions(va_recs, [int(np.argmax(r["utilities"])) for r in va_recs])
    test_oracle_agg = evaluate_reranker_predictions(te_recs, [int(np.argmax(r["utilities"])) for r in te_recs])

    for b_name, b_fam, v_agg, t_agg in [
        ("clean_drivor_baseline", "baseline", val_clean_agg, test_clean_agg),
        ("oracle_edit_pool_upper_bound", "oracle", val_oracle_agg, test_oracle_agg),
    ]:
        out_dir = args.output_dir / b_name
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "method_name": b_name,
            "family": b_fam,
            "val_clean": val_clean_agg,
            "val": v_agg,
            "test_clean": test_clean_agg,
            "test": t_agg,
        }
        dump_json(out_dir / "e2e_result.json", payload)
        wb = init_wandb_run(
            enabled=not args.no_wandb,
            project=args.wandb_project,
            name=b_name,
            group=args.wandb_group,
            config={"method_name": b_name, "family": b_fam, "n_edits": len(tr_recs[0]["names"])},
            tags=["algo_a", b_fam, "e2e_drivor"],
            project_root=PROJECT_ROOT,
        )
        if wb is not None:
            wb.log({**flatten_e2e_for_wandb("final_val", v_agg), **flatten_e2e_for_wandb("final_test", t_agg)})
            wb.finish()

    # 2. Train & evaluate each DrivoR-reaction-aware Reranker (with val-tuned safety threshold tau)
    for name, reg in models.items():
        reg.fit(x_tr, y_tr)

        # Tune minimum predicted utility margin over identity strictly on validation!
        best_tau, best_val_score = 0.0, -1e9
        va_preds = [reg.predict(r["x"]) for r in va_recs]
        for tau in np.linspace(0.0, 1.0, 21):
            picks = [
                int(np.argmax(p)) if (float(np.max(p)) - float(p[0])) >= tau else 0
                for p in va_preds
            ]
            agg_v = evaluate_reranker_predictions(va_recs, picks)
            if agg_v["e2e_composite_score"] > best_val_score:
                best_val_score, best_tau = agg_v["e2e_composite_score"], float(tau)

        va_picks = [int(np.argmax(p)) if (float(np.max(p)) - float(p[0])) >= best_tau else 0 for p in va_preds]
        te_preds = [reg.predict(r["x"]) for r in te_recs]
        te_picks = [int(np.argmax(p)) if (float(np.max(p)) - float(p[0])) >= best_tau else 0 for p in te_preds]

        v_agg = evaluate_reranker_predictions(va_recs, va_picks)
        t_agg = evaluate_reranker_predictions(te_recs, te_picks)

        out_dir = args.output_dir / name
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": reg, "tau": best_tau}, out_dir / "model.joblib")
        payload = {
            "method_name": name,
            "family": "drivor_reaction_reranker",
            "val_selected_tau": best_tau,
            "val_clean": val_clean_agg,
            "val": v_agg,
            "test_clean": test_clean_agg,
            "test": t_agg,
            "total_seconds": round(time.monotonic() - t_start, 2),
        }
        dump_json(out_dir / "e2e_result.json", payload)

        wb = init_wandb_run(
            enabled=not args.no_wandb,
            project=args.wandb_project,
            name=name,
            group=args.wandb_group,
            config={"method_name": name, "family": "drivor_reaction_reranker", "tau": best_tau, "n_edits": len(tr_recs[0]["names"])},
            tags=["algo_a", "reranker", "e2e_drivor"],
            project_root=PROJECT_ROOT,
        )
        if wb is not None:
            wb.log({**flatten_e2e_for_wandb("final_val", v_agg), **flatten_e2e_for_wandb("final_test", t_agg)})
            wb.finish()

        tm, td = t_agg["metrics"], t_agg["paired_vs_clean"]
        print(
            f"[{name}] TEST: qual={tm['quality_ooc_acc']*100:.2f}% ({td['delta_quality_ooc_pp']['mean']:+.2f}pp) | "
            f"regret={tm['top1_regret_pdms']:.2f} ({td['delta_top1_regret_pdms']['mean']:+.2f}) | "
            f"sel_PDMS={tm['selected_oracle_pdms']:.2f} ({td['delta_selected_pdms']['mean']:+.2f}) | "
            f"inv={tm['top1_invalid_rate']*100:.1f}% gate={t_agg['joint_e2e_gate_pass']} (tau={best_tau:.2f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
