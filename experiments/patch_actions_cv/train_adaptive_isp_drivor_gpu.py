"""Online GPU training & E2E evaluation of AdaptiveISP (NeurIPS 2024) with frozen DrivoR scorer.

Logs full ranking quality AND top-1 selection / regret / safety metrics to Weights & Biases (W&B):
  - Ranking: quality_ooc_acc (both-valid OOC), ooc_acc, native_acc, kendall_tau, spearman
  - Top-1 Selection: top1_regret_pdms, ooc_regret_pdms, selected_oracle_pdms, top1_invalid_rate,
    top1_near_best_rate, top1_flipped, top1_improved, top1_regressed
  - Paired Deltas vs Clean + Log-Cluster Bootstrap 95% CI + Joint E2E Gate
  - Stage 1..5 trade-off (Table 5) & Module usage frequencies (Table 4)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.adaptive_isp.isp_modules import ISP_MODULE_COSTS, ISP_MODULE_NAMES
from src.cv_algorithms.adaptive_isp.online_agent import OnlineAdaptiveISPAgent
from src.cv_algorithms.e2e_metrics import (
    aggregate_e2e_rows,
    compute_scene_e2e_metrics,
    flatten_e2e_for_wandb,
    init_wandb_run,
)
from src.utils.io import dump_json
from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths

add_experiment_paths(PROJECT_ROOT)

from build_bank import image_input, load_model

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def drivor_forward_rgb(
    model: torch.nn.Module,
    rgb_4cam: torch.Tensor,
    trajectories: torch.Tensor,
    ego_token: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Differentiable forward through frozen DrivoR from `[1, 4, 3, 672, 1148]` RGB in `[0, 1]`."""
    norm_img = (rgb_4cam - mean) / std
    memory = model.image_backbone(norm_img, model.scene_embeds.repeat(len(norm_img), 1, 1, 1))
    scores = model._score_trajectories(trajectories, memory, ego_token)
    return scores[0]


def differentiable_e2e_loss(
    scores: torch.Tensor,
    oracle: torch.Tensor,
    components: torch.Tensor,
    sources: np.ndarray,
    native_weight: float = 0.3,
    regret_weight: float = 1.0,
    invalid_weight: float = 0.5,
) -> torch.Tensor:
    """Differentiable E2E task loss D(s) combining ranking quality, top-1 soft regret, and safety."""
    valid_oracle = torch.isfinite(oracle)
    s = scores[valid_oracle]
    y = oracle[valid_oracle]
    c = components[valid_oracle]
    src = sources[valid_oracle.cpu().numpy()]

    is_native = torch.from_numpy(src == "native").to(s.device)
    is_fully_valid = c[:, :4].prod(dim=-1) > 0.5

    def _pair_logistic_loss(mask: torch.Tensor) -> torch.Tensor:
        idx = torch.where(mask)[0]
        if len(idx) < 2:
            return torch.tensor(0.0, device=s.device)
        sm, ym = s[idx], y[idx]
        dy = ym[:, None] - ym[None, :]
        ds = sm[:, None] - sm[None, :]
        pair_ok = dy > 1e-3
        if not pair_ok.any():
            return torch.tensor(0.0, device=s.device)
        weights = dy[pair_ok].clamp(0.01, 1.0)
        return (F.softplus(-4.0 * ds[pair_ok]) * weights).sum() / (weights.sum() + 1e-6)

    loss_ooc_quality = _pair_logistic_loss((~is_native) & is_fully_valid)
    loss_ooc_all = _pair_logistic_loss(~is_native)
    loss_native = _pair_logistic_loss(is_native)

    # Smooth Top-1 selection regret & invalid-top1 probability
    probs = F.softmax(12.0 * (s - s.max()), dim=0)
    soft_regret = y.max() - (probs * y).sum()
    soft_invalid = (probs * (~is_fully_valid).float()).sum()

    return (
        loss_ooc_quality
        + 0.5 * loss_ooc_all
        + native_weight * loss_native
        + regret_weight * soft_regret
        + invalid_weight * soft_invalid
    )


def load_scene_bundle(
    entry: dict,
    run_dir: Path,
    model: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict:
    token = entry["token"]
    bank = np.load(run_dir / "candidate_bank" / f"{token}.npz")
    oracle_npz = np.load(run_dir / "metrics" / f"{token}_oracle.npz")
    norm_img, _, _ = image_input(entry)
    rgb = (norm_img * std + mean).clamp(0.0, 1.0)
    tr = torch.from_numpy(bank["trajectories"]).float().cuda()[None]
    ego = torch.from_numpy(bank["ego"][-1]).float().cuda()[None]
    with torch.no_grad():
        et = model.hist_encoding(ego)[:, None]

    return {
        "token": token,
        "log": entry["log"],
        "split": entry["split"],
        "rgb": rgb,
        "trajectories": tr,
        "ego_token": et,
        "oracle_t": torch.from_numpy(oracle_npz["oracle"]).float().cuda(),
        "comp_t": torch.from_numpy(oracle_npz["components"]).float().cuda(),
        "oracle_np": oracle_npz["oracle"],
        "comp_np": oracle_npz["components"],
        "sources": bank["sources"],
    }


@torch.no_grad()
def evaluate_split_e2e(
    agent: OnlineAdaptiveISPAgent,
    model: torch.nn.Module,
    entries: List[dict],
    run_dir: Path,
    mean: torch.Tensor,
    std: torch.Tensor,
    max_stages: int = 5,
) -> dict:
    """Evaluate clean vs. AdaptiveISP across stages 1..max_stages with full E2E metrics + CIs."""
    agent.eval()
    clean_rows: List[dict] = []
    stage_rows: Dict[int, List[dict]] = {t: [] for t in range(1, max_stages + 1)}
    logs: List[str] = []
    mod_counter = collections.Counter()

    for entry in entries:
        bundle = load_scene_bundle(entry, run_dir, model, mean, std)
        logs.append(bundle["log"])
        curr_rgb = bundle["rgb"].clone()

        t0_c = time.perf_counter()
        s_clean = drivor_forward_rgb(model, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
        torch.cuda.synchronize()
        clean_ms = (time.perf_counter() - t0_c) * 1000.0
        s_clean_np = s_clean.cpu().numpy()
        clean_rows.append(
            compute_scene_e2e_metrics(
                s_clean_np, bundle["oracle_np"], bundle["comp_np"], bundle["sources"], inference_ms=clean_ms
            )
        )

        used = torch.zeros((1, agent.num_modules), device=curr_rgb.device)
        t_isp_start = time.perf_counter()
        for t in range(max_stages):
            stage_frac = torch.tensor([t / float(max_stages)], device=curr_rgb.device)
            mod_logits, raw_params, _ = agent.forward_policy_value(curr_rgb, used, stage_frac, mask_used=True)
            m_idx = int(mod_logits.argmax(dim=-1).item())
            mod_counter[ISP_MODULE_NAMES[m_idx]] += 1
            used[0, m_idx] = 1.0
            curr_rgb = agent.apply_selected_module(curr_rgb, m_idx, raw_params)

            s_t = drivor_forward_rgb(model, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t_isp_start) * 1000.0
            stage_rows[t + 1].append(
                compute_scene_e2e_metrics(
                    s_t.cpu().numpy(),
                    bundle["oracle_np"],
                    bundle["comp_np"],
                    bundle["sources"],
                    clean_scores_np=s_clean_np,
                    inference_ms=elapsed_ms,
                )
            )

    clean_agg = aggregate_e2e_rows(clean_rows, clean_rows, logs)
    stages_agg = {
        f"stage_{t}": aggregate_e2e_rows(stage_rows[t], clean_rows, logs)
        for t in range(1, max_stages + 1)
    }

    return {
        "n_scenes": len(entries),
        "clean": clean_agg,
        "stages": stages_agg,
        "module_usage_pct": {
            name: round(100.0 * mod_counter[name] / max(1, len(entries)), 2)
            for name in ISP_MODULE_NAMES
        },
    }


def _selection_score(agg: dict, criterion: str) -> float:
    if criterion == "quality":
        return float(agg["metrics"]["quality_ooc_acc"])
    if criterion == "regret":
        return -float(agg["metrics"]["top1_regret_pdms"])
    # joint_e2e: composite balancing quality ranking + selected top-1 PDMS + regret + safety
    return float(agg["e2e_composite_score"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-name", default="adaptive_isp_drivor")
    parser.add_argument("--run-dir", type=Path, default=SHARED_BANK_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/cv_deep_20261209/adaptive_isp_drivor")
    parser.add_argument("--max-stages", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--lambda-cost", type=float, default=0.0)
    parser.add_argument("--native-weight", type=float, default=0.3)
    parser.add_argument("--regret-weight", type=float, default=1.0)
    parser.add_argument("--invalid-weight", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--per-camera-params", action="store_true")
    parser.add_argument("--select-by", choices=("joint_e2e", "quality", "regret"), default="joint_e2e")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "cv-ad-visual-interactions"))
    parser.add_argument("--wandb-group", default="algo_a_e2e_benchmark")
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.wandb_name or args.method_name
    wb = init_wandb_run(
        enabled=not args.no_wandb,
        project=args.wandb_project,
        name=run_name,
        group=args.wandb_group,
        config=vars(args) | {"run_dir": str(args.run_dir), "output_dir": str(args.output_dir)},
        tags=["algo_a", "adaptive_isp", "e2e_drivor"],
        project_root=PROJECT_ROOT,
    )

    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    print(f"[{args.method_name}] Loading frozen DrivoR backbone...", flush=True)
    drivor = load_model().eval().requires_grad_(False)
    agent = OnlineAdaptiveISPAgent(
        num_cameras=4, hidden_dim=128, dropout=0.5, per_camera_params=args.per_camera_params
    ).cuda()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.lr)

    scenes = json.loads((PROJECT_ROOT / "data/manifest.json").read_text())["scenes"]
    train_entries = [e for e in scenes if e["split"] == "train"]
    val_entries = [e for e in scenes if e["split"] == "val"]
    test_entries = [e for e in scenes if e["split"] == "test"]

    if args.smoke:
        train_entries, val_entries, test_entries = train_entries[:2], val_entries[:2], test_entries[:2]
        args.epochs = 2

    best_score = -1e9
    best_stage_key = f"stage_{args.max_stages}"
    history = []
    t_start = time.monotonic()
    total_steps = max(1, args.epochs * len(train_entries))
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        agent.train()
        rng = np.random.default_rng(args.seed + epoch)
        order = rng.permutation(len(train_entries))
        ep_losses, ep_rewards = [], []

        for idx in order:
            entry = train_entries[int(idx)]
            bundle = load_scene_bundle(entry, args.run_dir, drivor, mean, std)
            progress = global_step / float(total_steps)
            global_step += 1

            lr_now = args.lr * (0.1 ** (3.0 * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            ent_coef = 0.05 * (1.0 - progress)

            curr_rgb = bundle["rgb"].clone()
            used = torch.zeros((1, agent.num_modules), device=curr_rgb.device)

            with torch.no_grad():
                s_init = drivor_forward_rgb(drivor, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
                prev_d = float(differentiable_e2e_loss(
                    s_init, bundle["oracle_t"], bundle["comp_t"], bundle["sources"],
                    native_weight=args.native_weight, regret_weight=args.regret_weight, invalid_weight=args.invalid_weight,
                ).item())

            logps, vals, entropies, rewards, task_losses = [], [], [], [], []
            for t in range(args.max_stages):
                stage_frac = torch.tensor([t / float(args.max_stages)], device=curr_rgb.device)
                stage_rgb = curr_rgb.detach()
                mod_logits, raw_params, val = agent.forward_policy_value(stage_rgb, used, stage_frac, mask_used=True)
                dist = Categorical(logits=mod_logits)
                a_mod = dist.sample()
                m_idx = int(a_mod.item())

                next_rgb = agent.apply_selected_module(stage_rgb, m_idx, raw_params)
                s_next = drivor_forward_rgb(drivor, next_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
                d_next = differentiable_e2e_loss(
                    s_next, bundle["oracle_t"], bundle["comp_t"], bundle["sources"],
                    native_weight=args.native_weight, regret_weight=args.regret_weight, invalid_weight=args.invalid_weight,
                )

                img_mean = float(next_rgb.detach().mean().item())
                is_trunc = (img_mean < 0.05) or (img_mean > 0.95)
                cost = float(ISP_MODULE_COSTS[ISP_MODULE_NAMES[m_idx]])
                r_t = (prev_d - float(d_next.detach().item())) - args.lambda_cost * cost
                if is_trunc:
                    r_t -= 1.0

                logps.append(dist.log_prob(a_mod))
                vals.append(val)
                entropies.append(dist.entropy())
                rewards.append(r_t)
                task_losses.append(d_next)

                used = used.clone()
                used[0, m_idx] = 1.0
                curr_rgb = next_rgb
                prev_d = float(d_next.detach().item())
                if is_trunc:
                    break

            returns = []
            g = 0.0
            for r_t in reversed(rewards):
                g = r_t + args.gamma * g
                returns.insert(0, g)
            ret_t = torch.tensor(returns, dtype=torch.float32, device=curr_rgb.device)
            val_t = torch.cat(vals, dim=0)
            logp_t = torch.cat(logps, dim=0)
            ent_t = torch.cat(entropies, dim=0)
            adv_t = ret_t - val_t.detach()

            total_loss = -(logp_t * adv_t).mean() + 0.5 * F.smooth_l1_loss(val_t, ret_t) + torch.stack(task_losses).mean() - ent_coef * ent_t.mean()
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
            optimizer.step()

            ep_losses.append(float(total_loss.item()))
            ep_rewards.append(float(sum(rewards)))

        val_res = evaluate_split_e2e(agent, drivor, val_entries, args.run_dir, mean, std, max_stages=args.max_stages)
        # Pick best stage on validation (supports AdaptiveISP Table 5 early-stage trade-off!)
        ep_best_stage = max(
            val_res["stages"].keys(),
            key=lambda sk: _selection_score(val_res["stages"][sk], args.select_by),
        )
        v_agg = val_res["stages"][ep_best_stage]
        v_m = v_agg["metrics"]
        v_d = v_agg["paired_vs_clean"]

        print(
            f"[{args.method_name}] Ep {epoch:02d}/{args.epochs} ({ep_best_stage}): "
            f"val_qual={v_m['quality_ooc_acc']*100:.2f}% ({v_d['delta_quality_ooc_pp']['mean']:+.2f}pp) | "
            f"val_regret={v_m['top1_regret_pdms']:.2f} ({v_d['delta_top1_regret_pdms']['mean']:+.2f}) | "
            f"val_sel_PDMS={v_m['selected_oracle_pdms']:.2f} ({v_d['delta_selected_pdms']['mean']:+.2f}) | "
            f"inv={v_m['top1_invalid_rate']*100:.1f}% gate={v_agg['joint_e2e_gate_pass']} ({time.monotonic()-t_start:.1f}s)",
            flush=True,
        )

        if wb is not None:
            log_payload = {
                "epoch": epoch,
                "train/loss": float(np.mean(ep_losses)),
                "train/reward": float(np.mean(ep_rewards)),
                "train/lr": lr_now,
                "val/best_stage_num": int(ep_best_stage.split("_")[-1]),
                **flatten_e2e_for_wandb("val", v_agg),
            }
            for sk, s_agg in val_res["stages"].items():
                log_payload[f"val_stages/{sk}_delta_quality_pp"] = s_agg["paired_vs_clean"]["delta_quality_ooc_pp"]["mean"]
                log_payload[f"val_stages/{sk}_delta_regret_pdms"] = s_agg["paired_vs_clean"]["delta_top1_regret_pdms"]["mean"]
                log_payload[f"val_stages/{sk}_e2e_score"] = s_agg["e2e_composite_score"]
            wb.log(log_payload, step=epoch)

        history.append({"epoch": epoch, "train_reward": float(np.mean(ep_rewards)), "best_stage": ep_best_stage})
        torch.save(agent.state_dict(), args.output_dir / "last.pt")
        cur_score = _selection_score(v_agg, args.select_by)
        if cur_score > best_score:
            best_score = cur_score
            best_stage_key = ep_best_stage
            torch.save(agent.state_dict(), args.output_dir / "best_val.pt")

    # Final evaluation on val & held-out test using strictly val-selected checkpoint + stage!
    agent.load_state_dict(torch.load(args.output_dir / "best_val.pt", map_location="cuda"))
    best_val_full = evaluate_split_e2e(agent, drivor, val_entries, args.run_dir, mean, std, max_stages=args.max_stages)
    test_full = evaluate_split_e2e(agent, drivor, test_entries, args.run_dir, mean, std, max_stages=args.max_stages)

    # Standardized E2E result payload consumed by summarize_algo_a_leaderboard.py
    result = {
        "method_name": args.method_name,
        "family": "adaptive_isp_online",
        "selected_stage": best_stage_key,
        "config": vars(args) | {"run_dir": str(args.run_dir), "output_dir": str(args.output_dir)},
        "val_clean": best_val_full["clean"],
        "val": best_val_full["stages"][best_stage_key],
        "val_all_stages": best_val_full["stages"],
        "test_clean": test_full["clean"],
        "test": test_full["stages"][best_stage_key],
        "test_all_stages": test_full["stages"],
        "module_usage_pct_test": test_full["module_usage_pct"],
        "history": history,
        "total_seconds": round(time.monotonic() - t_start, 2),
    }
    dump_json(args.output_dir / "e2e_result.json", result)

    if wb is not None:
        wb.log({
            **flatten_e2e_for_wandb("final_val", result["val"]),
            **flatten_e2e_for_wandb("final_test", result["test"]),
            **{f"module_usage_pct/{k}": v for k, v in test_full["module_usage_pct"].items()},
        })
        wb.finish()

    tm = result["test"]["metrics"]
    td = result["test"]["paired_vs_clean"]
    print(
        f"\n=== [{args.method_name}] FINAL HELD-OUT TEST ({best_stage_key}) ===\n"
        f"  Quality OOC:  {tm['quality_ooc_acc']*100:.2f}% ({td['delta_quality_ooc_pp']['mean']:+.2f}pp, CI [{td['delta_quality_ooc_pp']['ci_low']:+.2f}, {td['delta_quality_ooc_pp']['ci_high']:+.2f}])\n"
        f"  All OOC:      {tm['ooc_acc']*100:.2f}% ({td['delta_ooc_pp']['mean']:+.2f}pp)\n"
        f"  Native Acc:   {tm['native_acc']*100:.2f}% ({td['delta_native_pp']['mean']:+.2f}pp)\n"
        f"  Top-1 Regret: {tm['top1_regret_pdms']:.2f} PDMS ({td['delta_top1_regret_pdms']['mean']:+.2f})\n"
        f"  Top-1 PDMS:   {tm['selected_oracle_pdms']:.2f} ({td['delta_selected_pdms']['mean']:+.2f})\n"
        f"  Top-1 Invalid:{tm['top1_invalid_rate']*100:.2f}% | Near-Best: {tm['top1_near_best_rate']*100:.1f}% | Gate: {result['test']['joint_e2e_gate_pass']}\n"
        f"  Saved -> {args.output_dir / 'e2e_result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
