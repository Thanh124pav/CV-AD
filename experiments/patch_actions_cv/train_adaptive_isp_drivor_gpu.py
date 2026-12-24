"""Online GPU training of AdaptiveISP (NeurIPS 2024) end-to-end with frozen DrivoR scorer.

Connects the 10-module differentiable ISP pool (Exposure, White Balance, CCM, Gamma, Denoise,
Sharpen/Blur, Tone Mapping, Contrast, Saturation, Desaturation) directly to the frozen DrivoR
trajectory scorer on `/mnt/data/thanhpv/CV-AD`:
  - Module parameters `pi_Theta` receive exact task-loss gradients backpropagated through the
    differentiable ISP modules and frozen DrivoR (`model.image_backbone` + `_score_trajectories`).
  - Module selector `pi_M` and critic `V` train via Actor-Critic using exact step reward
    `r_t = (D(s_t) - D(s_{t+1})) - lambda_c * cost(m_t)` with decaying entropy penalty `lambda_e`.
  - Evaluates clean vs. AdaptiveISP on val/test (Quality OOC acc, All OOC acc, Native acc,
    Top-1 Regret, Module usage frequencies [Table 4], and Stage 1..5 trade-off [Table 5]).
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import dump_json
from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths
from src.utils.ranking import rank_metrics

add_experiment_paths(PROJECT_ROOT)

from build_bank import image_input, load_model
from src.cv_algorithms.adaptive_isp.isp_modules import ISP_MODULE_COSTS, ISP_MODULE_NAMES
from src.cv_algorithms.adaptive_isp.online_agent import OnlineAdaptiveISPAgent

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
    return scores[0]  # (N_cand,)


def differentiable_ranking_loss(
    scores: torch.Tensor,
    oracle: torch.Tensor,
    components: torch.Tensor,
    sources: np.ndarray,
    native_weight: float = 0.3,
    regret_weight: float = 0.5,
) -> torch.Tensor:
    """Differentiable driving-ranking error D(s) replacing YOLOv3 detection loss in AdaptiveISP.

    Focuses on both-valid OOC quality pairs + native preservation + smooth top-1 regret.
    """
    valid_oracle = torch.isfinite(oracle)
    s = scores[valid_oracle]
    y = oracle[valid_oracle]
    c = components[valid_oracle]
    src = sources[valid_oracle.cpu().numpy()]

    is_native = torch.from_numpy(src == "native").to(s.device)
    is_fully_valid = (c[:, :4].prod(dim=-1) > 0.5)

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
        # Weight pairs by oracle gap so larger quality differences matter more
        weights = dy[pair_ok].clamp(0.01, 1.0)
        return (F.softplus(-4.0 * ds[pair_ok]) * weights).sum() / (weights.sum() + 1e-6)

    loss_ooc_quality = _pair_logistic_loss((~is_native) & is_fully_valid)
    loss_ooc_all = _pair_logistic_loss(~is_native)
    loss_native = _pair_logistic_loss(is_native)

    # Smooth top-1 regret via softmax temperature over all labelled candidates
    probs = F.softmax(10.0 * (s - s.max()), dim=0)
    soft_regret = y.max() - (probs * y).sum()

    return loss_ooc_quality + 0.5 * loss_ooc_all + native_weight * loss_native + regret_weight * soft_regret


def scene_eval_metrics(scores_np: np.ndarray, oracle_np: np.ndarray, comp_np: np.ndarray, sources: np.ndarray) -> dict:
    """Compute canonical CV-AD evaluation metrics (quality OOC, all OOC, native, regret)."""
    rm = rank_metrics(scores_np, oracle_np, sources)
    valid = np.isfinite(scores_np) & np.isfinite(oracle_np)
    s, y, c, src = scores_np[valid], oracle_np[valid], comp_np[valid], sources[valid]
    fully_valid = np.prod(c[:, :4], axis=1) == 1
    q_mask = (src != "native") & fully_valid
    q_idx = np.flatnonzero(q_mask)
    if len(q_idx) >= 2:
        i, j = np.triu_indices(len(q_idx), 1)
        dy = y[q_idx[i]] - y[q_idx[j]]
        ds = s[q_idx[i]] - s[q_idx[j]]
        ok = np.abs(dy) > 1e-6
        q_acc = float(np.where(np.abs(ds[ok]) <= 1e-8, 0.5, (ds[ok] * dy[ok] > 0).astype(float)).mean()) if ok.any() else float("nan")
    else:
        q_acc = float("nan")

    return {
        "quality_ooc_acc": q_acc,
        "ooc_acc": rm["new_acc"],
        "native_acc": rm["native_acc"],
        "regret": rm["regret"],
        "selected_oracle": rm["selected_oracle"],
    }


def load_scene_bundle(
    entry: dict,
    run_dir: Path,
    model: torch.nn.Module,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> dict:
    """Load RGB image in [0, 1], fixed trajectories, ego embedding, and oracle labels for one scene."""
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
def evaluate_split(
    agent: OnlineAdaptiveISPAgent,
    model: torch.nn.Module,
    entries: List[dict],
    run_dir: Path,
    mean: torch.Tensor,
    std: torch.Tensor,
    max_stages: int = 5,
) -> dict:
    """Evaluate clean vs. AdaptiveISP at every stage t=1..max_stages on `entries`."""
    agent.eval()
    clean_rows = []
    stage_rows: Dict[int, List[dict]] = {t: [] for t in range(1, max_stages + 1)}
    mod_counter = collections.Counter()

    for entry in entries:
        bundle = load_scene_bundle(entry, run_dir, model, mean, std)
        curr_rgb = bundle["rgb"].clone()
        s_clean = drivor_forward_rgb(model, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
        clean_rows.append(scene_eval_metrics(s_clean.cpu().numpy(), bundle["oracle_np"], bundle["comp_np"], bundle["sources"]))

        used = torch.zeros((1, agent.num_modules), device=curr_rgb.device)
        for t in range(max_stages):
            stage_frac = torch.tensor([t / float(max_stages)], device=curr_rgb.device)
            mod_logits, raw_params, _ = agent.forward_policy_value(curr_rgb, used, stage_frac, mask_used=True)
            m_idx = int(mod_logits.argmax(dim=-1).item())
            mod_counter[ISP_MODULE_NAMES[m_idx]] += 1
            used[0, m_idx] = 1.0
            curr_rgb = agent.apply_selected_module(curr_rgb, m_idx, raw_params)

            s_t = drivor_forward_rgb(model, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
            stage_rows[t + 1].append(
                scene_eval_metrics(s_t.cpu().numpy(), bundle["oracle_np"], bundle["comp_np"], bundle["sources"])
            )

    def _agg(rows: List[dict]) -> dict:
        return {
            k: float(np.nanmean([r[k] for r in rows]))
            for k in ("quality_ooc_acc", "ooc_acc", "native_acc", "regret", "selected_oracle")
        }

    total_picks = max(1, sum(mod_counter.values()))
    return {
        "n_scenes": len(entries),
        "clean": _agg(clean_rows),
        "stages": {f"stage_{t}": _agg(stage_rows[t]) for t in range(1, max_stages + 1)},
        "module_usage_pct": {
            name: round(100.0 * mod_counter[name] / max(1, len(entries)), 2) for name in ISP_MODULE_NAMES
        },
        "total_module_calls": total_picks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=SHARED_BANK_RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs/cv_deep_20261209/adaptive_isp_drivor")
    parser.add_argument("--max-stages", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-5, help="AdaptiveISP Appendix A.1 initial LR (3e-5)")
    parser.add_argument("--lambda-cost", type=float, default=0.0, help="Computational cost penalty (Table 4)")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--per-camera-params", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-scene 2-epoch GPU sanity check")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mean = IMAGENET_MEAN.cuda()
    std = IMAGENET_STD.cuda()

    print("Loading frozen DrivoR backbone...", flush=True)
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
        train_entries = train_entries[:2]
        val_entries = val_entries[:2]
        test_entries = test_entries[:2]
        args.epochs = 2

    print(
        f"AdaptiveISP-DrivoR online GPU training: train={len(train_entries)}, val={len(val_entries)}, "
        f"test={len(test_entries)}, stages={args.max_stages}, lambda_c={args.lambda_cost}",
        flush=True,
    )

    best_val_q = -1e9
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

            # AdaptiveISP Appendix A.1 LR decay: 0.1 ** (3 * iter / iter_total)
            lr_now = args.lr * (0.1 ** (3.0 * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            # AdaptiveISP Eq. 10 decaying entropy coefficient
            ent_coef = 0.05 * (1.0 - progress)

            curr_rgb = bundle["rgb"].clone()
            used = torch.zeros((1, agent.num_modules), device=curr_rgb.device)

            with torch.no_grad():
                s_init = drivor_forward_rgb(drivor, curr_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
                prev_d = float(differentiable_ranking_loss(
                    s_init, bundle["oracle_t"], bundle["comp_t"], bundle["sources"]
                ).item())

            logps, vals, entropies, rewards, task_losses, trunc_flags = [], [], [], [], [], []

            for t in range(args.max_stages):
                stage_frac = torch.tensor([t / float(args.max_stages)], device=curr_rgb.device)
                # Detach image between stages so each stage's ISP parameter gradient stays clean & low-VRAM
                stage_rgb = curr_rgb.detach()
                mod_logits, raw_params, val = agent.forward_policy_value(stage_rgb, used, stage_frac, mask_used=True)
                dist = Categorical(logits=mod_logits)
                a_mod = dist.sample()
                m_idx = int(a_mod.item())

                next_rgb = agent.apply_selected_module(stage_rgb, m_idx, raw_params)

                # Differentiable task loss D(s_{t+1}) through frozen DrivoR -> backprops into pi_Theta!
                s_next = drivor_forward_rgb(drivor, next_rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
                d_next = differentiable_ranking_loss(
                    s_next, bundle["oracle_t"], bundle["comp_t"], bundle["sources"]
                )

                # Appendix C.2 Eq. 24: truncation check on abnormal brightness
                img_mean = float(next_rgb.detach().mean().item())
                is_trunc = (img_mean < 0.05) or (img_mean > 0.95)

                # Eq. 4 & Eq. 9-11: step reward r_t = D(s_t) - D(s_{t+1}) - lambda_c * cost
                cost = float(ISP_MODULE_COSTS[ISP_MODULE_NAMES[m_idx]])
                r_t = (prev_d - float(d_next.detach().item())) - args.lambda_cost * cost
                if is_trunc:
                    r_t -= 1.0

                logps.append(dist.log_prob(a_mod))
                vals.append(val)
                entropies.append(dist.entropy())
                rewards.append(r_t)
                task_losses.append(d_next)
                trunc_flags.append(is_trunc)

                used = used.clone()
                used[0, m_idx] = 1.0
                curr_rgb = next_rgb
                prev_d = float(d_next.detach().item())
                if is_trunc:
                    break

            # Discounted returns with Eq. 23-24 terminated/truncated V-masking
            returns = []
            g = 0.0
            for r_t in reversed(rewards):
                g = r_t + args.gamma * g
                returns.insert(0, g)
            ret_t = torch.tensor(returns, dtype=torch.float32, device=curr_rgb.device)
            val_t = torch.cat(vals, dim=0)
            logp_t = torch.cat(logps, dim=0)
            ent_t = torch.cat(entropies, dim=0)
            adv_t = (ret_t - val_t.detach())

            # Combined AdaptiveISP update:
            #   1. Actor-Critic loss for pi_M & V
            #   2. Direct differentiable DrivoR task loss for pi_Theta
            #   3. Decaying entropy bonus (Eq. 10)
            actor_loss = -(logp_t * adv_t).mean()
            critic_loss = F.smooth_l1_loss(val_t, ret_t)
            param_task_loss = torch.stack(task_losses).mean()
            total_loss = actor_loss + 0.5 * critic_loss + param_task_loss - ent_coef * ent_t.mean()

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
            optimizer.step()

            ep_losses.append(float(total_loss.item()))
            ep_rewards.append(float(sum(rewards)))

        val_res = evaluate_split(agent, drivor, val_entries, args.run_dir, mean, std, max_stages=args.max_stages)
        val_t5 = val_res["stages"][f"stage_{args.max_stages}"]
        val_clean = val_res["clean"]
        delta_q = (val_t5["quality_ooc_acc"] - val_clean["quality_ooc_acc"]) * 100.0
        delta_reg = (val_t5["regret"] - val_clean["regret"]) * 100.0

        history.append({"epoch": epoch, "train_reward": float(np.mean(ep_rewards)), "val": val_res})
        print(
            f"[Epoch {epoch:02d}/{args.epochs}] tr_rew={np.mean(ep_rewards):+.4f} | "
            f"VAL quality={val_t5['quality_ooc_acc']*100:.2f}% ({delta_q:+.2f}pp vs clean) "
            f"ooc={val_t5['ooc_acc']*100:.2f}% native={val_t5['native_acc']*100:.2f}% "
            f"regret={val_t5['regret']*100:.2f} ({delta_reg:+.2f}) ({time.monotonic()-t_start:.1f}s)",
            flush=True,
        )

        torch.save(agent.state_dict(), args.output_dir / "last.pt")
        if val_t5["quality_ooc_acc"] > best_val_q:
            best_val_q = val_t5["quality_ooc_acc"]
            torch.save(agent.state_dict(), args.output_dir / "best_val.pt")

    # Final held-out test evaluation using best validation checkpoint (selected strictly on val)
    agent.load_state_dict(torch.load(args.output_dir / "best_val.pt", map_location="cuda"))
    best_val_res = evaluate_split(agent, drivor, val_entries, args.run_dir, mean, std, max_stages=args.max_stages)
    test_res = evaluate_split(agent, drivor, test_entries, args.run_dir, mean, std, max_stages=args.max_stages)

    summary = {
        "config": vars(args) | {"run_dir": str(args.run_dir), "output_dir": str(args.output_dir)},
        "best_val": best_val_res,
        "test": test_res,
        "history": history,
        "total_seconds": round(time.monotonic() - t_start, 2),
    }
    dump_json(args.output_dir / "metrics.json", summary)
    print("\n=== Final Held-Out Test Results (Best Val Checkpoint) ===", flush=True)
    print(json.dumps({"clean": test_res["clean"], "stages": test_res["stages"], "module_usage_pct": test_res["module_usage_pct"]}, indent=2), flush=True)
    print(f"Saved -> {args.output_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
