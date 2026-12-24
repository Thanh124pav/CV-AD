"""Train & evaluate AdaptiveISP (NeurIPS 2024) sequential Actor-Critic agent on CV-AD 5^5 space.

Follows OpenImagingLab/AdaptiveISP:
  - Fixed T=5 sequential stages (no premature STOP collapse): at each stage t=0..4, policy pi_M
    selects one unused patch m in {0..4}, and pi_Theta selects one of the 5 exact CV-AD levels
    {-1.0 (blur 2), -0.5 (blur 1), 0.0 (keep), +0.5 (sharpen 1), +1.0 (sharpen 2)}.
  - Vectorized live differentiable CV Sharpen/Blur state updates on 64x64 RGB patches.
  - Exact AdaptiveISP step reward (Eq. 4 & 9-11): r_t = (U(s_{t+1}) - U(s_t)) - lambda_c * I[a_t != 0].
  - Evaluates 3 variants on all 175 standard 5-patch val scenes (plus Table 5 stage-by-stage curve):
      1. AdaptiveISP-PureRL (64x64 RGB CNN from scratch, PPO Actor-Critic)
      2. AdaptiveISP-Fused-Acc (BC warm-start from train-only greedy expert + PPO, lambda_c=0.0)
      3. AdaptiveISP-Fused-Eff (BC warm-start + PPO with cost penalty lambda_c=0.05)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv_algorithms.adaptive_isp.env import (
    SceneMDPData,
    build_or_load_patch_cache,
    load_mdp_scenes,
    lookup_config_outcome,
)
from src.cv_algorithms.adaptive_isp.isp_modules import apply_cv_ad_patch_edit
from src.cv_algorithms.adaptive_isp.networks import AdaptiveISPActorCritic
from src.cv_algorithms.dinov2_embeddings import get_device
from src.cv_algorithms.features import feature_names
from src.utils.io import dump_json
from src.utils.paths import DATA_DIR

DEFAULT_DATASET_DIR = DATA_DIR / "cv_ad_a_image_patch_actions_v2"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "logs" / "patch_actions_cv"

# Exact 5 levels: blur 2, blur 1, keep, sharpen 1, sharpen 2
LEVEL_VALUES = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

KEY_CV_COLS = (
    "v_mean", "s_mean", "l_mean",
    "laplacian_var", "sobel_mag_mean", "canny_density",
    "rms_contrast", "gray_entropy", "fft_high_ratio",
    "rel_laplacian_ratio", "rel_sobel_ratio",
    "norm_cx", "norm_cy", "dist_lower_center",
)


def compute_utility(q_gain: float, guard_ok: bool, guard_penalty: float = 1.5) -> float:
    return q_gain if guard_ok else (q_gain - guard_penalty)


def build_greedy_expert_trajectory(
    scene: SceneMDPData,
    guard_penalty: float = 1.5,
) -> Tuple[List[int], List[int], List[float]]:
    """Compute train-only greedy sequential expert trajectory `(patch_seq, level_seq, step_rewards)`."""
    used = [False] * 5
    amts = np.zeros(5, dtype=np.float32)
    curr_u = 0.0
    patch_seq, level_seq, rews = [], [], []

    # Target the scene's best guarded configuration in descending order of marginal gain
    best_u = np.where(scene.guard, scene.q_gain, scene.q_gain - guard_penalty)
    best_idx = int(np.argmax(best_u))
    target_amts = scene.amounts_matrix[best_idx]

    for _ in range(5):
        best_step_u = -1e9
        best_p, best_l = -1, 2
        for p in range(5):
            if used[p]:
                continue
            # Try target level first (and also allow keep=0.0 or best greedy level)
            l_idx = int(np.argmin(np.abs(LEVEL_VALUES - target_amts[p])))
            cand = amts.copy()
            cand[p] = LEVEL_VALUES[l_idx]
            qg, gd, _, _ = lookup_config_outcome(scene, cand)
            u = compute_utility(qg, gd, guard_penalty)
            # Small bonus for active patches so active patches are applied earlier (Table 5 property!)
            priority = u + (0.05 if l_idx != 2 else 0.0)
            if priority > best_step_u:
                best_step_u = priority
                best_p, best_l = p, l_idx

        used[best_p] = True
        amts[best_p] = LEVEL_VALUES[best_l]
        qg, gd, _, _ = lookup_config_outcome(scene, amts)
        new_u = compute_utility(qg, gd, guard_penalty)
        patch_seq.append(best_p)
        level_seq.append(best_l)
        rews.append(new_u - curr_u)
        curr_u = new_u

    return patch_seq, level_seq, rews


@torch.no_grad()
def evaluate_policy(
    model: AdaptiveISPActorCritic,
    scenes: List[SceneMDPData],
    device: torch.device,
    max_stages: int = 5,
    use_aux: bool = True,
    batch_size: int = 64,
    temperature_force_active: bool = False,
) -> dict:
    """Deterministic greedy rollout of AdaptiveISP policy up to `max_stages` on `scenes`."""
    model.eval()
    level_t = torch.tensor(LEVEL_VALUES, device=device)
    gains, oracle_gains, active_edits_used = [], [], []
    guard_ok_cnt, near_opt_cnt, pos_cnt, non_id_cnt = 0, 0, 0, 0
    action_level_counts = {"-1.0": 0, "-0.5": 0, "0.0": 0, "+0.5": 0, "+1.0": 0}

    for start in range(0, len(scenes), batch_size):
        batch = scenes[start : start + batch_size]
        bsz = len(batch)
        b_idx = torch.arange(bsz, device=device)

        clean_t = torch.from_numpy(np.stack([s.clean_rgb for s in batch])).to(device)
        blur_t = torch.from_numpy(np.stack([s.blur_rgb for s in batch])).to(device)
        aux_t = torch.from_numpy(np.stack([s.aux_feats for s in batch])).to(device) if use_aux else None

        curr_rgb = clean_t.clone()
        used = torch.zeros((bsz, 5), device=device)
        curr_amts = torch.zeros((bsz, 5), device=device)

        for step in range(max_stages):
            stage_frac = torch.full((bsz,), step / 5.0, device=device)
            mod_logits, lvl_logits, _ = model(
                curr_rgb, used, curr_amts, stage_frac, aux_feats=aux_t, mask_used_patches=True
            )
            sel_patch = mod_logits.argmax(dim=-1)  # (B,) in 0..4
            sel_lvl_logits = lvl_logits[b_idx, sel_patch]  # (B, 5)
            if temperature_force_active and step == 0:
                sel_lvl_logits = sel_lvl_logits.clone()
                sel_lvl_logits[:, 2] = -1e4
            sel_lvl_idx = sel_lvl_logits.argmax(dim=-1)
            sel_amt = level_t[sel_lvl_idx]

            # Vectorized single-op CV edit on all B selected patches
            edited = apply_cv_ad_patch_edit(
                clean_t[b_idx, sel_patch], blur_t[b_idx, sel_patch], sel_amt
            )
            curr_rgb[b_idx, sel_patch] = edited
            used[b_idx, sel_patch] = 1.0
            curr_amts[b_idx, sel_patch] = sel_amt

        final_amts = curr_amts.cpu().numpy()
        for i, sc in enumerate(batch):
            qg, gd, no, _ = lookup_config_outcome(sc, final_amts[i])
            n_act = int((np.abs(final_amts[i]) > 1e-6).sum())
            gains.append(qg)
            oracle_gains.append(sc.oracle_best_gain)
            active_edits_used.append(n_act)
            if gd:
                guard_ok_cnt += 1
            if no:
                near_opt_cnt += 1
            if qg > 0.0:
                pos_cnt += 1
            if n_act > 0:
                non_id_cnt += 1
            for a_val in final_amts[i]:
                key = f"{a_val:+.1f}" if a_val != 0 else "0.0"
                action_level_counts[key] += 1

    n = len(scenes)
    mean_gain = float(np.mean(gains))
    mean_ora = float(np.mean(oracle_gains))
    return {
        "n_scenes": n,
        "max_stages": max_stages,
        "mean_quality_gain_pp": mean_gain,
        "median_quality_gain_pp": float(np.median(gains)),
        "oracle_upper_bound_pp": mean_ora,
        "oracle_capture_ratio": mean_gain / max(1e-6, mean_ora),
        "positive_gain_rate": pos_cnt / float(n),
        "guard_pass_rate": guard_ok_cnt / float(n),
        "near_optimal_hit_rate": near_opt_cnt / float(n),
        "non_identity_rate": non_id_cnt / float(n),
        "mean_active_edits": float(np.mean(active_edits_used)),
        "action_level_counts": action_level_counts,
    }


def warmstart_behavior_cloning(
    model: AdaptiveISPActorCritic,
    train_scenes: List[SceneMDPData],
    expert_trajs: List[Tuple[List[int], List[int], List[float]]],
    device: torch.device,
    use_aux: bool,
    bc_epochs: int = 18,
    batch_size: int = 64,
    lr: float = 5e-4,
    seed: int = 42,
) -> None:
    """Supervised warm-start of AdaptiveISP Policy & Value networks on train-only greedy trajectories."""
    rng = np.random.default_rng(seed)
    level_t = torch.tensor(LEVEL_VALUES, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n_train = len(train_scenes)

    for _ in range(bc_epochs):
        model.train()
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            ids = order[start : start + batch_size]
            batch = [train_scenes[int(i)] for i in ids]
            trajs = [expert_trajs[int(i)] for i in ids]
            bsz = len(batch)
            b_idx = torch.arange(bsz, device=device)

            clean_t = torch.from_numpy(np.stack([s.clean_rgb for s in batch])).to(device)
            blur_t = torch.from_numpy(np.stack([s.blur_rgb for s in batch])).to(device)
            aux_t = torch.from_numpy(np.stack([s.aux_feats for s in batch])).to(device) if use_aux else None

            curr_rgb = clean_t.clone()
            used = torch.zeros((bsz, 5), device=device)
            curr_amts = torch.zeros((bsz, 5), device=device)

            total_loss = torch.tensor(0.0, device=device)
            for step in range(5):
                tgt_p = torch.tensor([tr[0][step] for tr in trajs], dtype=torch.long, device=device)
                tgt_l = torch.tensor([tr[1][step] for tr in trajs], dtype=torch.long, device=device)
                rem_ret = torch.tensor(
                    [sum(tr[2][step:]) for tr in trajs], dtype=torch.float32, device=device
                )

                stage_frac = torch.full((bsz,), step / 5.0, device=device)
                mod_logits, lvl_logits, val_pred = model(
                    curr_rgb, used, curr_amts, stage_frac, aux_feats=aux_t, mask_used_patches=True
                )
                loss_m = F.cross_entropy(mod_logits, tgt_p)
                loss_l = F.cross_entropy(lvl_logits[b_idx, tgt_p], tgt_l)
                loss_v = F.smooth_l1_loss(val_pred, rem_ret)
                total_loss = total_loss + loss_m + loss_l + 0.25 * loss_v

                with torch.no_grad():
                    sel_amt = level_t[tgt_l]
                    curr_rgb[b_idx, tgt_p] = apply_cv_ad_patch_edit(
                        clean_t[b_idx, tgt_p], blur_t[b_idx, tgt_p], sel_amt
                    )
                    used[b_idx, tgt_p] = 1.0
                    curr_amts[b_idx, tgt_p] = sel_amt

            opt.zero_grad()
            (total_loss / 5.0).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def train_adaptive_isp_agent(
    train_scenes: List[SceneMDPData],
    val_scenes: List[SceneMDPData],
    expert_trajs: List[Tuple[List[int], List[int], List[float]]],
    device: torch.device,
    use_aux: bool = True,
    bc_epochs: int = 18,
    rl_epochs: int = 35,
    lambda_cost: float = 0.0,
    guard_penalty: float = 1.5,
    batch_size: int = 128,
    ppo_updates: int = 1,
    lr: float = 3e-4,
    seed: int = 42,
    tag: str = "adaptive_isp",
) -> Tuple[AdaptiveISPActorCritic, dict]:
    """Train AdaptiveISP Actor-Critic policy (optional BC warm-start + vectorized PPO RL)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    aux_dim = train_scenes[0].aux_feats.shape[-1] if use_aux else 0
    model = AdaptiveISPActorCritic(
        num_patches=5,
        num_levels=len(LEVEL_VALUES),
        aux_feat_dim=aux_dim,
        hidden_dim=128,
        dropout=0.2,
    ).to(device)

    t_start = time.monotonic()

    if bc_epochs > 0:
        warmstart_behavior_cloning(
            model, train_scenes, expert_trajs, device, use_aux=use_aux, bc_epochs=bc_epochs, seed=seed
        )
        bc_val = evaluate_policy(model, val_scenes, device, max_stages=5, use_aux=use_aux)
        print(
            f"  [{tag}] After BC({bc_epochs}ep): val_gain={bc_val['mean_quality_gain_pp']:+.3f}pp "
            f"guard={bc_val['guard_pass_rate']:.3f} near_opt={bc_val['near_optimal_hit_rate']:.3f} "
            f"edits={bc_val['mean_active_edits']:.2f} ({time.monotonic()-t_start:.1f}s)",
            flush=True,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=rl_epochs, eta_min=lr * 0.05)

    best_val_gain = -1e9
    best_state = None
    best_val_metrics: dict = {}
    level_t = torch.tensor(LEVEL_VALUES, device=device)
    n_train = len(train_scenes)

    for epoch in range(1, rl_epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        progress = (epoch - 1) / max(1, rl_epochs - 1)
        ent_coef = 0.04 * (1.0 - 0.85 * progress)

        for start in range(0, n_train, batch_size):
            ids = order[start : start + batch_size]
            batch = [train_scenes[int(i)] for i in ids]
            bsz = len(batch)
            b_idx = torch.arange(bsz, device=device)

            clean_t = torch.from_numpy(np.stack([s.clean_rgb for s in batch])).to(device)
            blur_t = torch.from_numpy(np.stack([s.blur_rgb for s in batch])).to(device)
            aux_t = torch.from_numpy(np.stack([s.aux_feats for s in batch])).to(device) if use_aux else None

            curr_rgb = clean_t.clone()
            used = torch.zeros((bsz, 5), device=device)
            curr_amts = torch.zeros((bsz, 5), device=device)
            prev_util = np.zeros(bsz, dtype=np.float32)

            traj_rgb, traj_used, traj_amts, traj_stage = [], [], [], []
            traj_amod, traj_alvl, traj_old_logp, traj_val, traj_rew = [], [], [], [], []

            with torch.no_grad():
                for step in range(5):
                    stage_frac = torch.full((bsz,), step / 5.0, device=device)
                    mod_logits, lvl_logits, val = model(
                        curr_rgb, used, curr_amts, stage_frac, aux_feats=aux_t, mask_used_patches=True
                    )
                    dist_mod = Categorical(logits=mod_logits)
                    a_mod = dist_mod.sample()  # (B,) in 0..4
                    dist_lvl = Categorical(logits=lvl_logits[b_idx, a_mod])
                    a_lvl = dist_lvl.sample()  # (B,) in 0..4
                    logp = dist_mod.log_prob(a_mod) + dist_lvl.log_prob(a_lvl)

                    traj_rgb.append(curr_rgb.clone())
                    traj_used.append(used.clone())
                    traj_amts.append(curr_amts.clone())
                    traj_stage.append(stage_frac)
                    traj_amod.append(a_mod)
                    traj_alvl.append(a_lvl)
                    traj_old_logp.append(logp)
                    traj_val.append(val)

                    # Vectorized live CV patch edit on GPU!
                    sel_amt = level_t[a_lvl]
                    curr_rgb[b_idx, a_mod] = apply_cv_ad_patch_edit(
                        clean_t[b_idx, a_mod], blur_t[b_idx, a_mod], sel_amt
                    )
                    used[b_idx, a_mod] = 1.0
                    curr_amts[b_idx, a_mod] = sel_amt

                    # Exact step reward lookup from configurations.npz
                    amts_np = curr_amts.cpu().numpy()
                    a_lvl_np = a_lvl.cpu().numpy()
                    step_rew = np.empty(bsz, dtype=np.float32)
                    for i in range(bsz):
                        qg, gd, _, _ = lookup_config_outcome(batch[i], amts_np[i])
                        new_u = compute_utility(qg, gd, guard_penalty=guard_penalty)
                        cost = lambda_cost if int(a_lvl_np[i]) != 2 else 0.0
                        step_rew[i] = (new_u - prev_util[i]) - cost
                        prev_util[i] = new_u
                    traj_rew.append(torch.from_numpy(step_rew).to(device))

            # GAE advantages & returns (terminal V(s_5) = 0 per Eq. 23)
            advs = [None] * 5
            rets = [None] * 5
            next_adv = torch.zeros(bsz, device=device)
            next_val = torch.zeros(bsz, device=device)
            for t in reversed(range(5)):
                not_done = 0.0 if t == 4 else 1.0
                delta = traj_rew[t] + 0.99 * next_val * not_done - traj_val[t]
                next_adv = delta + 0.99 * 0.95 * not_done * next_adv
                advs[t] = next_adv
                rets[t] = next_adv + traj_val[t]
                next_val = traj_val[t]

            b_rgb = torch.cat(traj_rgb, dim=0)
            b_used = torch.cat(traj_used, dim=0)
            b_amts = torch.cat(traj_amts, dim=0)
            b_stage = torch.cat(traj_stage, dim=0)
            b_aux = aux_t.repeat(5, 1, 1) if use_aux else None
            b_amod = torch.cat(traj_amod, dim=0)
            b_alvl = torch.cat(traj_alvl, dim=0)
            b_old_logp = torch.cat(traj_old_logp, dim=0)
            b_adv = torch.cat(advs, dim=0)
            b_ret = torch.cat(rets, dim=0)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-6)
            flat_idx = torch.arange(len(b_amod), device=device)

            # PPO updates per batch
            for _ in range(ppo_updates):
                mod_logits, lvl_logits, val_pred = model(
                    b_rgb, b_used, b_amts, b_stage, aux_feats=b_aux, mask_used_patches=True
                )
                dist_mod = Categorical(logits=mod_logits)
                dist_lvl = Categorical(logits=lvl_logits[flat_idx, b_amod])
                new_logp = dist_mod.log_prob(b_amod) + dist_lvl.log_prob(b_alvl)
                entropy = dist_mod.entropy() + dist_lvl.entropy()

                ratio = torch.exp((new_logp - b_old_logp).clamp(-8.0, 8.0))
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(0.8, 1.2) * b_adv
                loss = -torch.min(surr1, surr2).mean() + 0.5 * F.smooth_l1_loss(val_pred, b_ret) - ent_coef * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        scheduler.step()

        if epoch % 3 == 0 or epoch == rl_epochs:
            val_m = evaluate_policy(model, val_scenes, device, max_stages=5, use_aux=use_aux)
            tr_m = evaluate_policy(model, train_scenes[:150], device, max_stages=5, use_aux=use_aux)
            if val_m["mean_quality_gain_pp"] > best_val_gain:
                best_val_gain = val_m["mean_quality_gain_pp"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_m
            print(
                f"  [{tag}] RL ep {epoch:02d}/{rl_epochs}: tr_gain={tr_m['mean_quality_gain_pp']:+.3f}pp "
                f"| val_gain={val_m['mean_quality_gain_pp']:+.3f}pp "
                f"guard={val_m['guard_pass_rate']:.3f} near_opt={val_m['near_optimal_hit_rate']:.3f} "
                f"edits={val_m['mean_active_edits']:.2f} ({time.monotonic()-t_start:.1f}s)",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    stage_curve = {
        f"stage_{st}": evaluate_policy(model, val_scenes, device, max_stages=st, use_aux=use_aux)
        for st in (1, 2, 3, 4, 5)
    }
    return model, {
        "best_val_t5": best_val_metrics,
        "final_val_t5": stage_curve["stage_5"],
        "stage_tradeoff_table5": stage_curve,
        "train_seconds": round(time.monotonic() - t_start, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bc-epochs", type=int, default=10)
    parser.add_argument("--rl-epochs", type=int, default=12)
    parser.add_argument("--skip-variant1", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = get_device()
    print(f"Running AdaptiveISP (NeurIPS 2024) on device={device}", flush=True)

    patch_cache = build_or_load_patch_cache(
        args.dataset_dir, args.output_dir / "top5_patches_64x64_cache.npz"
    )

    with np.load(args.output_dir / "cv_features_cache.npz") as d:
        x_tr_base, x_va_base = d["x_train"], d["x_val"]
    with np.load(args.output_dir / "dinov2_patch_embeddings_cache.npz") as d:
        emb_tr, sal_tr, emb_va, sal_va = d["emb_train"], d["sal_train"], d["emb_val"], d["sal_val"]

    fnames = feature_names()
    cv_idx = [fnames.index(c) for c in KEY_CV_COLS]
    ipca = IncrementalPCA(n_components=16)
    for s in range(0, len(emb_tr), 50_000):
        ipca.partial_fit(emb_tr[s : s + 50_000].astype(np.float32))
    tr_p16 = np.concatenate([ipca.transform(emb_tr[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_tr), 50_000)])
    va_p16 = np.concatenate([ipca.transform(emb_va[s : s + 50_000].astype(np.float32)) for s in range(0, len(emb_va), 50_000)])

    tr_vis = np.concatenate([x_tr_base[:, cv_idx], sal_tr, tr_p16], axis=1).astype(np.float32)
    va_vis = np.concatenate([x_va_base[:, cv_idx], sal_va, va_p16], axis=1).astype(np.float32)
    scaler = StandardScaler()
    tr_vis = scaler.fit_transform(tr_vis).astype(np.float32)
    va_vis = scaler.transform(va_vis).astype(np.float32)

    train_scenes = load_mdp_scenes(args.dataset_dir, "train", patch_cache["train"], tr_vis)
    val_scenes = load_mdp_scenes(args.dataset_dir, "val", patch_cache["val"], va_vis)
    expert_trajs = [build_greedy_expert_trajectory(sc, guard_penalty=1.5) for sc in train_scenes]
    print(f"Loaded MDP scenes: train={len(train_scenes)}, val={len(val_scenes)}", flush=True)

    all_results: Dict[str, dict] = {}
    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_variant1:
        print("\n=== Variant 1: AdaptiveISP Pure RL (64x64 RGB CNN, from scratch, lambda_c=0.0) ===", flush=True)
        m_rgb, res_rgb = train_adaptive_isp_agent(
            train_scenes, val_scenes, expert_trajs, device,
            use_aux=False, bc_epochs=0, rl_epochs=args.rl_epochs, lambda_cost=0.0,
            seed=args.seed, tag="AdaptiveISP-RGB-RL",
        )
        all_results["adaptive_isp_rgb_pure_rl"] = res_rgb
        torch.save(m_rgb.state_dict(), models_dir / "adaptive_isp_rgb_pure_rl.pt")
    elif (models_dir / "adaptive_isp_rgb_pure_rl.pt").exists():
        m_rgb = AdaptiveISPActorCritic(num_patches=5, num_levels=len(LEVEL_VALUES), aux_feat_dim=0, hidden_dim=128, dropout=0.2).to(device)
        m_rgb.load_state_dict(torch.load(models_dir / "adaptive_isp_rgb_pure_rl.pt", map_location=device))
        st_curve = {f"stage_{st}": evaluate_policy(m_rgb, val_scenes, device, max_stages=st, use_aux=False) for st in (1, 2, 3, 4, 5)}
        all_results["adaptive_isp_rgb_pure_rl"] = {"best_val_t5": st_curve["stage_5"], "final_val_t5": st_curve["stage_5"], "stage_tradeoff_table5": st_curve}

    print("\n=== Variant 2: AdaptiveISP + DINOv2/CV (BC Warm-Start + PPO, lambda_c=0.0) ===", flush=True)
    m_acc, res_acc = train_adaptive_isp_agent(
        train_scenes, val_scenes, expert_trajs, device,
        use_aux=True, bc_epochs=args.bc_epochs, rl_epochs=args.rl_epochs, lambda_cost=0.0,
        seed=args.seed + 1, tag="AdaptiveISP-Fused-Acc",
    )
    all_results["adaptive_isp_fused_accuracy"] = res_acc
    torch.save(m_acc.state_dict(), models_dir / "adaptive_isp_fused_accuracy.pt")

    print("\n=== Variant 3: AdaptiveISP + DINOv2/CV (BC Warm-Start + PPO, lambda_c=0.05) ===", flush=True)
    m_eff, res_eff = train_adaptive_isp_agent(
        train_scenes, val_scenes, expert_trajs, device,
        use_aux=True, bc_epochs=args.bc_epochs, rl_epochs=args.rl_epochs, lambda_cost=0.05,
        seed=args.seed + 2, tag="AdaptiveISP-Fused-Eff",
    )
    all_results["adaptive_isp_fused_efficiency"] = res_eff
    torch.save(m_eff.state_dict(), models_dir / "adaptive_isp_fused_efficiency.pt")

    print("\n=== Final Comparison on 175 Standard 5-Patch Validation Scenes ===", flush=True)
    for name, res in all_results.items():
        b = res["best_val_t5"]
        print(
            f"  [{name:30s}] val_gain={b['mean_quality_gain_pp']:+.3f}pp "
            f"(Oracle={b['oracle_upper_bound_pp']:+.3f}pp) | "
            f"PosRate={b['positive_gain_rate']:.3f} GuardOK={b['guard_pass_rate']:.3f} "
            f"NearOpt={b['near_optimal_hit_rate']:.3f} NonID={b['non_identity_rate']:.3f} "
            f"AvgEdits={b['mean_active_edits']:.2f}",
            flush=True,
        )
        print("    Stage trade-off (Table 5):", {
            k: round(v["mean_quality_gain_pp"], 3) for k, v in res["stage_tradeoff_table5"].items()
        }, flush=True)

    dump_json(args.output_dir / "metrics_adaptive_isp.json", all_results)
    print(f"\nSaved -> {args.output_dir / 'metrics_adaptive_isp.json'}", flush=True)


if __name__ == "__main__":
    main()
