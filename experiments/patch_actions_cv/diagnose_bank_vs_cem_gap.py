"""Causal diagnostic suite for the In-Bank vs. End-to-End CEM performance gap.

Investigates two core questions:
  1. WHY do fixed-bank metrics (pairwise quality accuracy, native accuracy,
     top-1 hit, regret) improve while live End-to-End CEM PDMS drops and
     invalid rate rises?
  2. ARE current fixed-bank metrics insufficient to reflect CEM behavior, and
     which CEM-aligned proxy metrics actually predict true E2E CEM outcomes?

Runs four coupled diagnostic experiments in a single reproducible pipeline
(separate predict / oracle / analyze processes to isolate portable DrivoR vs.
official NAVSIM `navsim` package namespaces):

  - Exp 1 (Stage-Swap Factorial Ablation):
      Isolates the exact ΔPDMS and ΔInvalid caused by:
        (a) Native Proposal generation (AdaptiveISP mode),
        (b) Native Anchor selection,
        (c) Iterative CEM search guidance (5x64 / 8 elites),
        (d) Final CEM-vs-Anchor symmetric vote, and
        (e) Post-search reranking (raw vs. validity-risk guarded).
  - Exp 2 (Iteration-by-Iteration CEM Goodhart & Centroid-Collapse Audit):
      Inspects `cem_optimize(..., trace=trace)` across iterations 0..5 to test
      whether the modified scorer exhibits:
        - Reward hacking / Goodharting (`pred` ↑ while true `oracle` ↓),
        - Invalid leakage into the top-8 elite basin,
        - Multi-modal elite splitting (`oracle(mean_of_elites) << mean(oracle(elites))`),
        - Manifold drift away from native proposals.
  - Exp 3 (Score-Scale & Comfort-Weight Sensitivity):
      Tests whether matching CEM-sample score standard deviation to baseline
      (keeping effective `comfort_weight=0.05` invariant) or freezing the
      `use_cem` vote recovers E2E PDMS.
  - Exp 4 (Metric Sufficiency & Correlation Benchmark):
      Computes legacy bank metrics + 25 new CEM-aligned proxy metrics on the
      exact same scenes and correlates per-scene Δmetric against true E2E
      CEM ΔPDMS and ΔInvalid, plus produces a Top-10 worst-regression dossier.

Supports both `--mode algo_a` (learned trajectory rerankers) and
`--mode adaptive_isp` (AdaptiveISP checkpoints), plus `--phase offline_bank`
for zero-GPU metric-correlation analysis on already-completed E2E runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SEEDS = (2, 3, 5)
CAMS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
SCORE_KEYS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=True))
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_entries(mode: str, split: str, algo_a_run: Path, max_scenes: int = 0) -> List[Dict[str, Any]]:
    if mode == "algo_a":
        manifest = json.loads((algo_a_run / "manifest.json").read_text())
        rows = [r for r in manifest["scenes"] if r["split"] == split]
    else:
        manifest = json.loads((ROOT / "data/manifest.json").read_text())
        rows = [r for r in manifest["scenes"] if r["split"] == split]
        for r in rows:
            r.setdefault("session", r["log"])
    if max_scenes > 0:
        rows = rows[:max_scenes]
    return rows


def _extract_trace_elites(trace: List[Dict[str, Any]], elite_k: int = 8) -> List[Dict[str, Any]]:
    """Extract per-iteration top-K elite trajectories, scores, and geometric centroid from CEM trace."""
    import numpy as np

    out: List[Dict[str, Any]] = []
    cem_step = 0
    for item in trace:
        if "samples_traj" not in item:
            continue
        cem_step += 1
        samples = item["samples_traj"][0].detach().cpu().numpy()  # (S, T, 3)
        scores_raw = item.get("scores", item.get("samples_score", None))
        if scores_raw is None:
            continue
        sc = scores_raw[0].detach().cpu().numpy().astype(np.float64)
        k = min(elite_k, len(sc))
        elite_idx = np.argsort(-sc, kind="mergesort")[:k]
        elites = samples[elite_idx]  # (K, T, 3)
        centroid = elites.mean(axis=0)  # (T, 3)
        # Re-normalize heading average circularly
        centroid[:, 2] = np.arctan2(np.sin(elites[:, :, 2]).mean(axis=0), np.cos(elites[:, :, 2]).mean(axis=0))
        # Spatial dispersion among elites (mean pairwise path L2 in meters)
        xy = elites[:, :, :2]
        diff = xy[:, None, :, :] - xy[None, :, :, :]
        pair_l2 = np.linalg.norm(diff, axis=-1).mean(axis=-1)
        iu = np.triu_indices(len(elites), 1)
        dispersion = float(pair_l2[iu].mean()) if len(iu[0]) > 0 else 0.0
        out.append(
            {
                "iter": cem_step,
                "raw_iter": int(item.get("iter", cem_step)),
                "elites": elites.astype(np.float32),
                "elite_scores": sc[elite_idx].astype(np.float32),
                "centroid": centroid.astype(np.float32),
                "dispersion_m": dispersion,
                "all_scores_std": float(np.std(sc)),
                "all_scores_mean": float(np.mean(sc)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Phase 1: GPU Prediction (Stage-Swap Factorial + CEM Trace + Bank Scores)
# ---------------------------------------------------------------------------


def predict_algo_a(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from algorithm_a_data import reserve_global
    from algorithm_a_runtime import Adapter
    from src.cv_algorithms.trajectory_reranker import calibrated_blend, numeric_features
    from src.utils.paths import add_experiment_paths

    add_experiment_paths(ROOT)
    from build_bank import corridor_weights, dcs, load_model, pooled_features
    from navsim.agents.utils import cem_utils as cu

    torch.set_num_threads(4)
    if args.reserve_gpu:
        reserve_global(torch)

    cfg_path = args.candidate_file or (args.algo_a_run / "final_config.json")
    config = json.loads(cfg_path.read_text())
    adapter = Adapter(config, device="cuda")
    entries = load_entries("algo_a", args.split, args.algo_a_run, args.max_scenes)

    model = load_model().eval().requires_grad_(False)
    capture: Dict[str, Any] = {}
    h_scorer = model.scorer.register_forward_hook(lambda m, a, o: capture.update(o[0]))
    h_memory = model.image_backbone.register_forward_hook(lambda m, a, o: capture.update(memory=o))
    vit = model.image_backbone.model.lora_vit

    def patch_hook(m: Any, a: Any, o: Any) -> None:
        y = F.layer_norm(o, (o.shape[-1],))
        gh, gw = vit.patch_embed.grid_size
        z = y[:, 16 + vit.num_prefix_tokens :].reshape(4, gh, gw, -1).permute(0, 3, 1, 2)
        capture["patches"] = F.adaptive_avg_pool2d(z, (12, 21)).flatten(2).transpose(1, 2)

    h_patch = vit.blocks[-1].register_forward_hook(patch_hook)

    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    arm_names = [
        "orig_orig_orig",
        "A_orig_orig",
        "orig_A_orig",
        "orig_orig_A",
        "A_orig_A",
        "A_A_A",
        "A_A_A_temp_matched",
        "A_A_A_comfort_0",
        "A_A_A_orig_vote_flag",
        "postsearch_A_raw",
        "postsearch_A_guarded",
    ]
    protocol = {
        "mode": "algo_a",
        "split": args.split,
        "candidate": config,
        "n_scenes": len(entries),
        "n_sessions": len({r["session"] for r in entries}),
        "seeds": list(args.seeds),
        "arms": arm_names,
        "trace_seeds": [args.seeds[0]],
        "description": (
            "Exp1 stage-swap factorial (Anchor x CEM x Vote + Postsearch) + "
            "Exp2 iter-by-iter CEM Goodhart & Centroid-Collapse trace + "
            "Exp3 score-scale/comfort calibration + Exp4 bank proxy scores."
        ),
    }
    dump_json(args.output_dir / "protocol.json", protocol)

    pred_dir = args.output_dir / "predictions"
    trace_dir = args.output_dir / "traces"
    bank_dir = args.output_dir / "bank_scores"
    for d in (pred_dir, trace_dir, bank_dir):
        d.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def eval_raw_and_a(
        tr: torch.Tensor,
        memory: torch.Tensor,
        patches: torch.Tensor,
        ego: torch.Tensor,
        ego_token: torch.Tensor,
        global_feat: torch.Tensor,
        bank: Any,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base = model._score_trajectories(tr, memory, ego_token)[0]
        logits = torch.stack([capture[k][0] for k in SCORE_KEYS], -1)
        numeric = numeric_features(tr[0], ego[0, -1], base, logits)
        if not adapter.needs_local:
            local = torch.zeros((len(base), 384), device="cuda")
        else:
            weights = corridor_weights(tr[0], bank["ks"], bank["rts"])
            _, local, _ = pooled_features(patches, weights)
        pred = adapter.predict(numeric, global_feat, local)
        return base, logits, pred

    with (args.output_dir / "diagnostics_meta.jsonl").open("w", buffering=1) as meta_log:
        for idx, entry in enumerate(entries):
            token = entry["token"]
            bank = np.load(entry["bank"])
            raw_img = np.stack(
                [
                    np.asarray(Image.open(entry["images"][c]).convert("RGB").resize((1148, 672)))
                    .copy()
                    .transpose(2, 0, 1)
                    for c in CAMS
                ]
            )
            image = ((torch.from_numpy(raw_img).float() / 255.0 - mean) / std)[None].cuda()
            ego = torch.from_numpy(bank["ego"]).float()[None].cuda()

            with torch.inference_mode():
                # 1. Fixed-bank scores for Exp 4 (exact comfort costs included!)
                native_out = model({"image": image, "ego_status": ego})
                native = native_out["proposals"]
                memory = capture["memory"]
                patches = capture["patches"]
                global_feat = patches.flatten(0, 1).float().mean(0)
                ego_token = model.hist_encoding(ego[:, -1])[:, None]
                speed, pa, pw = dcs._boundary_from_ego_status(ego, 0.5)

                bank_tr = torch.from_numpy(bank["trajectories"]).float()[None].cuda()
                bank_base, bank_logits, bank_pred = eval_raw_and_a(
                    bank_tr, memory, patches, ego, ego_token, global_feat, bank
                )
                is_native_bank = torch.from_numpy(bank["sources"] == "native").cuda()
                bank_score_a = adapter.blend(
                    bank_base, bank_pred, bank_base[is_native_bank], bank_pred[is_native_bank]
                )
                bank_comfort = cu.comfort_cost_from_traj(bank_tr, speed, pa, pw, 0.5)[0]
                np.savez_compressed(
                    bank_dir / f"{token}.npz",
                    orig_scores=bank_base.cpu().numpy(),
                    method_scores=bank_score_a.cpu().numpy(),
                    raw_pred=bank_pred.cpu().numpy(),
                    comfort_cost=bank_comfort.cpu().numpy(),
                    logits=bank_logits.cpu().numpy(),
                )

                # Native scores once (identical across seeds since generator is deterministic given image/ego)
                nat_base, nat_logits, nat_pred = eval_raw_and_a(
                    native, memory, patches, ego, ego_token, global_feat, bank
                )
                nat_score_a = adapter.blend(nat_base, nat_pred, nat_base, nat_pred)
                anchor_orig = native[0, int(nat_base.argmax())][None]
                anchor_a = native[0, int(nat_score_a.argmax())][None]

                def score_orig(tr: torch.Tensor) -> torch.Tensor:
                    return model._score_trajectories(tr, memory, ego_token)

                def score_a(tr: torch.Tensor) -> torch.Tensor:
                    b, _, p = eval_raw_and_a(tr, memory, patches, ego, ego_token, global_feat, bank)
                    return adapter.blend(b, p, nat_base, nat_pred)[None]

                def score_a_temp_matched(tr: torch.Tensor) -> torch.Tensor:
                    """Match live batch std to original scorer std so comfort_weight=0.05 stays scale-invariant."""
                    b, _, p = eval_raw_and_a(tr, memory, patches, ego, ego_token, global_feat, bank)
                    blended = adapter.blend(b, p, nat_base, nat_pred)
                    if len(b) > 1:
                        b_std = b.std(unbiased=False).clamp_min(1e-4)
                        a_std = blended.std(unbiased=False).clamp_min(1e-4)
                        blended = (blended - blended.mean()) / a_std * b_std + b.mean()
                    return blended[None]

                def vote_pick(
                    cem_traj: torch.Tensor,
                    cem_score_fn: Any,
                    anchor_traj: torch.Tensor,
                    cw: float = 0.05,
                ) -> Tuple[torch.Tensor, bool, float, float]:
                    cs = (
                        cem_score_fn(cem_traj[:, None]).squeeze(1)
                        - cw * cu.comfort_cost_from_traj(cem_traj[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )
                    asc = (
                        cem_score_fn(anchor_traj[:, None]).squeeze(1)
                        - cw * cu.comfort_cost_from_traj(anchor_traj[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )
                    use_cem = bool((cs > asc).item())
                    chosen = cem_traj if use_cem else anchor_traj
                    return chosen, use_cem, float(cs.item()), float(asc.item())

                names: List[str] = []
                trajs: List[np.ndarray] = []
                scene_traces: Dict[str, Any] = {
                    "token": token,
                    "session": entry["session"],
                    "native_proposals": native[0].cpu().numpy(),
                    "anchor_orig": anchor_orig[0].cpu().numpy(),
                    "anchor_method": anchor_a[0].cpu().numpy(),
                    "methods": {},
                }

                for seed in args.seeds:
                    # Run CEM under (anchor_orig, score_orig) with trace
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    tr_orig_orig: List[Dict[str, Any]] = []
                    cem_oo, _, _ = cu.cem_optimize(
                        score_orig,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_orig,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                        trace=tr_orig_orig,
                    )

                    # Run CEM under (anchor_a, score_orig)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_ao, _, _ = cu.cem_optimize(
                        score_orig,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_a,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                    )

                    # Run CEM under (anchor_orig, score_a)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_oa, _, _ = cu.cem_optimize(
                        score_a,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_orig,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                    )

                    # Run CEM under (anchor_a, score_a) with trace
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    tr_aa: List[Dict[str, Any]] = []
                    cem_aa, _, _ = cu.cem_optimize(
                        score_a,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_a,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                        trace=tr_aa,
                    )

                    # Exp 3a: Temperature-matched CEM (restore score std to orig)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_tm, _, _ = cu.cem_optimize(
                        score_a_temp_matched,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_a,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                    )

                    # Exp 3b: Comfort weight = 0 ablation
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_c0, _, _ = cu.cem_optimize(
                        score_a,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=anchor_a,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.0,
                        anchor_weight=0.5,
                    )

                    # Assemble all 8 factorial + scale arms via exact vote rules
                    p_ooo, u_ooo, cs_ooo, as_ooo = vote_pick(cem_oo, score_orig, anchor_orig, 0.05)
                    p_aoo, u_aoo, _, _ = vote_pick(cem_ao, score_orig, anchor_a, 0.05)
                    p_oao, u_oao, _, _ = vote_pick(cem_oa, score_orig, anchor_orig, 0.05)
                    p_ooa, u_ooa, _, _ = vote_pick(cem_oo, score_a, anchor_orig, 0.05)
                    p_aoa, u_aoa, _, _ = vote_pick(cem_ao, score_a, anchor_a, 0.05)
                    p_aaa, u_aaa, cs_aaa, as_aaa = vote_pick(cem_aa, score_a, anchor_a, 0.05)
                    p_tm, u_tm, _, _ = vote_pick(cem_tm, score_a_temp_matched, anchor_a, 0.05)
                    p_c0, u_c0, _, _ = vote_pick(cem_c0, score_a, anchor_a, 0.0)
                    # Exp 3c: A_A_A CEM but forced to use orig's use_cem boolean
                    p_ovf = cem_aa if u_ooo else anchor_a

                    # Postsearch arms over orig CEM pool (unchanged search trajectory distribution)
                    sampled = [t["samples_traj"][0].cuda() for t in tr_orig_orig if "samples_traj" in t]
                    pool = torch.cat([native[0], *sampled, cem_oo[0][None], p_ooo[0][None]], dim=0)
                    ref_idx = len(pool) - 1
                    pool_base, pool_logits, pool_pred = eval_raw_and_a(
                        pool[None], memory, patches, ego, ego_token, global_feat, bank
                    )
                    pool_comfort = cu.comfort_cost_from_traj(pool[None], speed, pa, pw, 0.5)[0]
                    pool_score_a = (
                        calibrated_blend(pool_base, pool_pred, nat_base, nat_pred, config["alpha"])
                        - 0.05 * pool_comfort
                    )
                    p_post_raw = pool[int(pool_score_a.argmax())][None]
                    # Validity-risk guarded postsearch
                    risk = pool_logits[:, :4].sigmoid()
                    allowed = ((risk[ref_idx] - risk).max(dim=-1).values <= 0.02) & (
                        pool_pred >= pool_pred[ref_idx]
                    )
                    allowed[ref_idx] = True
                    p_post_guard = pool[int(pool_score_a.masked_fill(~allowed, -1e6).argmax())][None]

                    arm_map = {
                        "orig_orig_orig": (p_ooo, u_ooo),
                        "A_orig_orig": (p_aoo, u_aoo),
                        "orig_A_orig": (p_oao, u_oao),
                        "orig_orig_A": (p_ooa, u_ooa),
                        "A_orig_A": (p_aoa, u_aoa),
                        "A_A_A": (p_aaa, u_aaa),
                        "A_A_A_temp_matched": (p_tm, u_tm),
                        "A_A_A_comfort_0": (p_c0, u_c0),
                        "A_A_A_orig_vote_flag": (p_ovf, u_ooo),
                        "postsearch_A_raw": (p_post_raw, True),
                        "postsearch_A_guarded": (p_post_guard, True),
                    }
                    for arm, (traj_t, use_flag) in arm_map.items():
                        names.append(f"{arm}_seed{seed}")
                        trajs.append(traj_t[0].cpu().numpy())

                    meta_log.write(
                        json.dumps(
                            {
                                "token": token,
                                "session": entry["session"],
                                "seed": seed,
                                "anchor_flipped": bool(int(nat_base.argmax()) != int(nat_score_a.argmax())),
                                "use_cem_orig": u_ooo,
                                "use_cem_A": u_aaa,
                                "use_cem_flipped": bool(u_ooo != u_aaa),
                                "cem_minus_anchor_orig": cs_ooo - as_ooo,
                                "cem_minus_anchor_A": cs_aaa - as_aaa,
                                "nat_std_orig": float(nat_base.std(unbiased=False).item()),
                                "nat_std_A": float(nat_score_a.std(unbiased=False).item()),
                            }
                        )
                        + "\n"
                    )

                    if seed == args.seeds[0]:
                        scene_traces["methods"]["orig"] = _extract_trace_elites(tr_orig_orig, elite_k=8)
                        scene_traces["methods"]["method"] = _extract_trace_elites(tr_aa, elite_k=8)
                        scene_traces["cem_mean_orig"] = cem_oo[0].cpu().numpy()
                        scene_traces["cem_mean_method"] = cem_aa[0].cpu().numpy()

            # Save arm predictions
            pred_path = pred_dir / f"{token}.npz"
            np.savez_compressed(pred_path, names=np.array(names), trajectories=np.array(trajs))

            # Save trace trajectories as a flat NPZ for fast oracle evaluation
            t_names: List[str] = []
            t_trajs: List[np.ndarray] = []
            t_meta: List[Dict[str, Any]] = []
            for mkey, anchor_arr, cem_arr in [
                ("orig", scene_traces["anchor_orig"], scene_traces["cem_mean_orig"]),
                ("method", scene_traces["anchor_method"], scene_traces["cem_mean_method"]),
            ]:
                t_names.append(f"{mkey}_iter0_anchor")
                t_trajs.append(anchor_arr)
                t_meta.append({"method": mkey, "iter": 0, "role": "anchor"})
                for step in scene_traces["methods"][mkey]:
                    it = step["iter"]
                    t_names.append(f"{mkey}_iter{it}_centroid")
                    t_trajs.append(step["centroid"])
                    t_meta.append(
                        {
                            "method": mkey,
                            "iter": it,
                            "role": "centroid",
                            "dispersion_m": step["dispersion_m"],
                            "all_scores_std": step["all_scores_std"],
                        }
                    )
                    for e_i in range(len(step["elites"])):
                        t_names.append(f"{mkey}_iter{it}_elite{e_i}")
                        t_trajs.append(step["elites"][e_i])
                        t_meta.append(
                            {
                                "method": mkey,
                                "iter": it,
                                "role": "elite",
                                "elite_rank": e_i,
                                "pred_score": float(step["elite_scores"][e_i]),
                            }
                        )
                t_names.append(f"{mkey}_iter6_cem_mean")
                t_trajs.append(cem_arr)
                t_meta.append({"method": mkey, "iter": 6, "role": "cem_mean"})

            np.savez_compressed(
                trace_dir / f"{token}.npz",
                names=np.array(t_names),
                trajectories=np.array(t_trajs, dtype=np.float32),
                native_proposals=scene_traces["native_proposals"].astype(np.float32),
                meta_json=json.dumps(t_meta),
            )

            if (idx + 1) % 10 == 0 or idx + 1 == len(entries):
                print(f"[DIAG_PREDICT algo_a] {idx + 1}/{len(entries)} ({token})", flush=True)

    for h in (h_scorer, h_memory, h_patch):
        h.remove()
    dump_json(
        args.output_dir / "predictions_frozen.json",
        {
            "prediction_sha256": {
                r["token"]: sha256_file(pred_dir / f"{r['token']}.npz") for r in entries
            }
        },
    )


def predict_adaptive_isp(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths

    add_experiment_paths(ROOT)
    import train_adaptive_isp_drivor_gpu as api
    from build_bank import dcs, image_input, load_model
    from navsim.agents.utils import cem_utils as cu

    torch.set_num_threads(4)
    entries = load_entries("adaptive_isp", args.split, args.algo_a_run, args.max_scenes)
    model = load_model().eval().requires_grad_(False)
    mean, std = api.IMAGENET_MEAN.cuda(), api.IMAGENET_STD.cuda()

    ckpt = args.isp_checkpoint
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError(f"AdaptiveISP checkpoint not found: {ckpt}")
    agent = api.OnlineAdaptiveISPAgent(per_camera_params=args.isp_per_camera).cuda()
    agent.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=True))
    agent.eval().requires_grad_(False)

    capture: Dict[str, Any] = {}
    h_mem = model.image_backbone.register_forward_hook(lambda m, i, o: capture.update(memory=o))

    arm_names = [
        "orig_orig_orig",
        "isp_prop_only",
        "isp_anchor_only",
        "isp_cem_only",
        "isp_vote_only",
        "isp_full",
        "isp_full_temp_matched",
        "isp_full_comfort_0",
        "isp_full_orig_vote_flag",
    ]
    dump_json(
        args.output_dir / "protocol.json",
        {
            "mode": "adaptive_isp",
            "split": args.split,
            "checkpoint": str(ckpt),
            "per_camera": bool(args.isp_per_camera),
            "n_scenes": len(entries),
            "n_sessions": len({r["session"] for r in entries}),
            "seeds": list(args.seeds),
            "arms": arm_names,
            "trace_seeds": [args.seeds[0]],
        },
    )

    pred_dir = args.output_dir / "predictions"
    trace_dir = args.output_dir / "traces"
    bank_dir = args.output_dir / "bank_scores"
    for d in (pred_dir, trace_dir, bank_dir):
        d.mkdir(parents=True, exist_ok=True)

    with (args.output_dir / "diagnostics_meta.jsonl").open("w", buffering=1) as meta_log:
        for idx, entry in enumerate(entries):
            token = entry["token"]
            bank = np.load(SHARED_BANK_RUN_DIR / "candidate_bank" / f"{token}.npz")
            img_orig, _, _ = image_input(entry)
            ego = torch.from_numpy(bank["ego"]).float().cuda()[None]

            with torch.inference_mode():
                rgb = (img_orig * std + mean).clamp(0, 1)
                used = torch.zeros((1, agent.num_modules), device="cuda")
                for stage in range(5):
                    logits, params, _ = agent.forward_policy_value(
                        rgb, used, torch.tensor([stage / 5.0], device="cuda")
                    )
                    mod = int(logits.argmax(-1).item())
                    rgb = agent.apply_selected_module(rgb, mod, params)
                    used[0, mod] = 1
                img_isp = (rgb - mean) / std

                out_orig = model({"image": img_orig, "ego_status": ego})
                nat_orig, anchor_orig = out_orig["proposals"], out_orig["trajectory"]
                mem_orig = capture.pop("memory")

                out_isp = model({"image": img_isp, "ego_status": ego})
                nat_isp, anchor_isp = out_isp["proposals"], out_isp["trajectory"]
                mem_isp = capture.pop("memory")

                hist = ego.flatten(-2) if model._config.full_history_status else ego[:, -1]
                et = model.hist_encoding(hist)[:, None]
                speed, pa, pw = dcs._boundary_from_ego_status(ego, 0.5)

                score_orig = lambda tr: model._score_trajectories(tr, mem_orig, et)
                score_isp = lambda tr: model._score_trajectories(tr, mem_isp, et)

                def score_isp_tm(tr: torch.Tensor) -> torch.Tensor:
                    s_i = model._score_trajectories(tr, mem_isp, et)[0]
                    s_o = model._score_trajectories(tr, mem_orig, et)[0]
                    if len(s_i) > 1:
                        s_i = (s_i - s_i.mean()) / s_i.std(unbiased=False).clamp_min(1e-4) * s_o.std(
                            unbiased=False
                        ).clamp_min(1e-4) + s_o.mean()
                    return s_i[None]

                # Fixed-bank scores for Exp 4
                bank_tr = torch.from_numpy(bank["trajectories"]).float()[None].cuda()
                bank_s_orig = score_orig(bank_tr)[0]
                bank_s_isp = score_isp(bank_tr)[0]
                bank_comfort = cu.comfort_cost_from_traj(bank_tr, speed, pa, pw, 0.5)[0]
                np.savez_compressed(
                    bank_dir / f"{token}.npz",
                    orig_scores=bank_s_orig.cpu().numpy(),
                    method_scores=bank_s_isp.cpu().numpy(),
                    comfort_cost=bank_comfort.cpu().numpy(),
                )

                # ISP picking anchor among CLEAN proposals
                nat_orig_scored_by_isp = score_isp(nat_orig)[0]
                anchor_isp_on_orig = nat_orig[0, int(nat_orig_scored_by_isp.argmax())][None]

                def vote_pick(
                    cem_traj: torch.Tensor,
                    fn: Any,
                    anc: torch.Tensor,
                    cw: float = 0.05,
                ) -> Tuple[torch.Tensor, bool, float, float]:
                    cs = (
                        fn(cem_traj[:, None]).squeeze(1)
                        - cw * cu.comfort_cost_from_traj(cem_traj[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )
                    asc = (
                        fn(anc[:, None]).squeeze(1)
                        - cw * cu.comfort_cost_from_traj(anc[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )
                    use_cem = bool((cs > asc).item())
                    return (cem_traj if use_cem else anc), use_cem, float(cs.item()), float(asc.item())

                names, trajs = [], []
                tr_orig_trace, tr_isp_trace = [], []
                cem_orig_saved, cem_isp_saved = None, None

                for seed in args.seeds:
                    # 1. Clean baseline
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    t_oo: List[Dict[str, Any]] = []
                    cem_oo, _, _ = cu.cem_optimize(
                        score_orig, nat_orig, speed, pa, pw, init_traj=anchor_orig,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5, trace=t_oo,
                    )
                    # 2. ISP proposals only (ISP nat/anchor, clean scorer in CEM & vote)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_po, _, _ = cu.cem_optimize(
                        score_orig, nat_isp, speed, pa, pw, init_traj=anchor_isp,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5,
                    )
                    # 3. ISP anchor only (clean proposals, ISP chooses anchor, clean CEM & vote)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_ao, _, _ = cu.cem_optimize(
                        score_orig, nat_orig, speed, pa, pw, init_traj=anchor_isp_on_orig,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5,
                    )
                    # 4. ISP CEM only (clean proposals & anchor, ISP guides CEM, clean vote)
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_co, _, _ = cu.cem_optimize(
                        score_isp, nat_orig, speed, pa, pw, init_traj=anchor_orig,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5,
                    )
                    # 5. Full ISP
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    t_ii: List[Dict[str, Any]] = []
                    cem_ii, _, _ = cu.cem_optimize(
                        score_isp, nat_isp, speed, pa, pw, init_traj=anchor_isp,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5, trace=t_ii,
                    )
                    # 6. Full ISP temp-matched
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_tm, _, _ = cu.cem_optimize(
                        score_isp_tm, nat_isp, speed, pa, pw, init_traj=anchor_isp,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.05, anchor_weight=0.5,
                    )
                    # 7. Full ISP comfort=0
                    torch.manual_seed(seed)
                    torch.cuda.manual_seed_all(seed)
                    cem_c0, _, _ = cu.cem_optimize(
                        score_isp, nat_isp, speed, pa, pw, init_traj=anchor_isp,
                        num_iterations=5, num_samples=64, num_elites=8, dt=0.5,
                        comfort_weight=0.0, anchor_weight=0.5,
                    )

                    p_ooo, u_ooo, cs_o, as_o = vote_pick(cem_oo, score_orig, anchor_orig, 0.05)
                    p_po, _, _, _ = vote_pick(cem_po, score_orig, anchor_isp, 0.05)
                    p_ao, _, _, _ = vote_pick(cem_ao, score_orig, anchor_isp_on_orig, 0.05)
                    p_co, _, _, _ = vote_pick(cem_co, score_orig, anchor_orig, 0.05)
                    p_vo, _, _, _ = vote_pick(cem_oo, score_isp, anchor_orig, 0.05)
                    p_ii, u_ii, cs_i, as_i = vote_pick(cem_ii, score_isp, anchor_isp, 0.05)
                    p_tm, _, _, _ = vote_pick(cem_tm, score_isp_tm, anchor_isp, 0.05)
                    p_c0, _, _, _ = vote_pick(cem_c0, score_isp, anchor_isp, 0.0)
                    p_ovf = cem_ii if u_ooo else anchor_isp

                    for arm, tr_t in [
                        ("orig_orig_orig", p_ooo),
                        ("isp_prop_only", p_po),
                        ("isp_anchor_only", p_ao),
                        ("isp_cem_only", p_co),
                        ("isp_vote_only", p_vo),
                        ("isp_full", p_ii),
                        ("isp_full_temp_matched", p_tm),
                        ("isp_full_comfort_0", p_c0),
                        ("isp_full_orig_vote_flag", p_ovf),
                    ]:
                        names.append(f"{arm}_seed{seed}")
                        trajs.append(tr_t[0].cpu().numpy())

                    meta_log.write(
                        json.dumps(
                            {
                                "token": token,
                                "session": entry["session"],
                                "seed": seed,
                                "use_cem_orig": u_ooo,
                                "use_cem_A": u_ii,
                                "use_cem_flipped": bool(u_ooo != u_ii),
                                "cem_minus_anchor_orig": cs_o - as_o,
                                "cem_minus_anchor_A": cs_i - as_i,
                                "proposal_shift_l2_m": float(
                                    (nat_isp[0, :, :, :2] - nat_orig[0, :, :, :2]).norm(dim=-1).mean().item()
                                ),
                            }
                        )
                        + "\n"
                    )

                    if seed == args.seeds[0]:
                        tr_orig_trace = _extract_trace_elites(t_oo, elite_k=8)
                        tr_isp_trace = _extract_trace_elites(t_ii, elite_k=8)
                        cem_orig_saved = cem_oo[0].cpu().numpy()
                        cem_isp_saved = cem_ii[0].cpu().numpy()

            np.savez_compressed(pred_dir / f"{token}.npz", names=np.array(names), trajectories=np.array(trajs))

            # Save trace trajectories
            t_names, t_trajs, t_meta = [], [], []
            for mkey, anc_arr, cem_arr, steps in [
                ("orig", anchor_orig[0].cpu().numpy(), cem_orig_saved, tr_orig_trace),
                ("method", anchor_isp[0].cpu().numpy(), cem_isp_saved, tr_isp_trace),
            ]:
                t_names.append(f"{mkey}_iter0_anchor")
                t_trajs.append(anc_arr)
                t_meta.append({"method": mkey, "iter": 0, "role": "anchor"})
                for st in steps:
                    it = st["iter"]
                    t_names.append(f"{mkey}_iter{it}_centroid")
                    t_trajs.append(st["centroid"])
                    t_meta.append(
                        {
                            "method": mkey,
                            "iter": it,
                            "role": "centroid",
                            "dispersion_m": st["dispersion_m"],
                            "all_scores_std": st["all_scores_std"],
                        }
                    )
                    for e_i in range(len(st["elites"])):
                        t_names.append(f"{mkey}_iter{it}_elite{e_i}")
                        t_trajs.append(st["elites"][e_i])
                        t_meta.append(
                            {
                                "method": mkey,
                                "iter": it,
                                "role": "elite",
                                "elite_rank": e_i,
                                "pred_score": float(st["elite_scores"][e_i]),
                            }
                        )
                t_names.append(f"{mkey}_iter6_cem_mean")
                t_trajs.append(cem_arr)
                t_meta.append({"method": mkey, "iter": 6, "role": "cem_mean"})

            np.savez_compressed(
                trace_dir / f"{token}.npz",
                names=np.array(t_names),
                trajectories=np.array(t_trajs, dtype=np.float32),
                native_proposals=nat_orig[0].cpu().numpy().astype(np.float32),
                meta_json=json.dumps(t_meta),
            )
            if (idx + 1) % 5 == 0 or idx + 1 == len(entries):
                print(f"[DIAG_PREDICT adaptive_isp] {idx + 1}/{len(entries)} ({token})", flush=True)

    h_mem.remove()
    dump_json(
        args.output_dir / "predictions_frozen.json",
        {"prediction_sha256": {r["token"]: sha256_file(pred_dir / f"{r['token']}.npz") for r in entries}},
    )


# ---------------------------------------------------------------------------
# Phase 2: Official NAVSIM PDMS Oracle (Deduplicated for speed)
# ---------------------------------------------------------------------------


def _eval_unique_trajectories(cache: Any, trajs: Any, evaluate_fn: Any) -> Dict[str, Any]:
    import numpy as np

    flat = np.round(trajs.reshape(len(trajs), -1), 5)
    _, uniq_idx, inv_idx = np.unique(flat, axis=0, return_index=True, return_inverse=True)
    res = evaluate_fn(cache, trajs[uniq_idx], check=True)
    expanded: Dict[str, Any] = {}
    for k, v in res.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(uniq_idx):
            expanded[k] = v[inv_idx]
        else:
            expanded[k] = v
    return expanded


def _oracle_worker(task: Tuple[str, str, Dict[str, Any]]) -> str:
    out_str, mode, entry = task
    import lzma
    import pickle
    import numpy as np

    from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths

    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate

    out_dir = Path(out_str)
    token = entry["token"]
    if mode == "algo_a":
        cachepath = Path(entry["source_root"]) / "metric_cache" / entry["log"] / "unknown" / token / "metric_cache.pkl"
        if not cachepath.exists():
            with np.load(entry["oracle"]) as z:
                cachepath = Path(str(z["metric_cache_path"]))
    else:
        cachepath = Path(json.loads((SHARED_BANK_RUN_DIR / "v2_cache_paths" / f"{token}.json").read_text())["metric_cache"])

    with lzma.open(cachepath, "rb") as f:
        cache = pickle.load(f)

    # 1. Factorial arm predictions
    with np.load(out_dir / "predictions" / f"{token}.npz") as z:
        arm_res = _eval_unique_trajectories(cache, z["trajectories"], evaluate)
        np.savez_compressed(out_dir / "oracle" / f"{token}.npz", names=z["names"], **arm_res)

    # 2. CEM iter-by-iter traces
    trace_path = out_dir / "traces" / f"{token}.npz"
    if trace_path.exists():
        with np.load(trace_path) as tz:
            tr_res = _eval_unique_trajectories(cache, tz["trajectories"], evaluate)
            np.savez_compressed(
                out_dir / "oracle_traces" / f"{token}.npz",
                names=tz["names"],
                meta_json=tz["meta_json"],
                native_proposals=tz["native_proposals"],
                trajectories=tz["trajectories"],
                **tr_res,
            )
    return token


def run_oracle(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    (args.output_dir / "oracle").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "oracle_traces").mkdir(parents=True, exist_ok=True)
    entries = load_entries(args.mode, args.split, args.algo_a_run, args.max_scenes)
    with ProcessPoolExecutor(max_workers=args.oracle_workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_oracle_worker, (str(args.output_dir), args.mode, e)) for e in entries]
        for i, fut in enumerate(as_completed(jobs)):
            tok = fut.result()
            if (i + 1) % 10 == 0 or i + 1 == len(entries):
                print(f"[DIAG_ORACLE {args.mode}] {i + 1}/{len(entries)} ({tok})", flush=True)


# ---------------------------------------------------------------------------
# Phase 3: Causal Synthesis, Metric Correlation & W&B Logging
# ---------------------------------------------------------------------------


def _paired_session_bootstrap(
    deltas: List[float],
    sessions: List[str],
    n_boot: int = 4000,
    seed: int = 20261226,
) -> List[float]:
    import numpy as np

    groups = sorted(set(sessions))
    if len(groups) < 2:
        m = float(np.mean(deltas)) if deltas else float("nan")
        return [m, m]
    d_arr = np.asarray(deltas, dtype=np.float64)
    s_arr = np.asarray(sessions)
    g_sum = np.array([d_arr[s_arr == g].sum() for g in groups])
    g_n = np.array([(s_arr == g).sum() for g in groups])
    draw = np.random.default_rng(seed).integers(len(groups), size=(n_boot, len(groups)))
    boot = g_sum[draw].sum(1) / g_n[draw].sum(1)
    return np.percentile(boot, [2.5, 97.5]).tolist()


def run_analyze(args: argparse.Namespace) -> None:
    import numpy as np

    from src.cv_algorithms.cem_gap_metrics import (
        compute_cem_aligned_bank_metrics,
        evaluate_metric_predictiveness,
        summarize_cem_trace_iterations,
    )
    from src.cv_algorithms.e2e_metrics import init_wandb_run
    from src.utils.paths import SHARED_BANK_RUN_DIR

    protocol = json.loads((args.output_dir / "protocol.json").read_text())
    arms: List[str] = protocol["arms"]
    seeds: List[int] = protocol["seeds"]
    full_arm = "A_A_A" if args.mode == "algo_a" else "isp_full"
    entries = load_entries(args.mode, args.split, args.algo_a_run, args.max_scenes)

    # --- Exp 1 & 3: Factorial & Scale Ablation Summary ---
    arm_scene_rows: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    for entry in entries:
        tok = entry["token"]
        with np.load(args.output_dir / "oracle" / f"{tok}.npz") as z:
            names_list = [str(x) for x in z["names"]]
            for arm in arms:
                ii = [i for i, nm in enumerate(names_list) if nm.rsplit("_seed", 1)[0] == arm]
                scores = z["oracle"][ii]
                comps = z["components"][ii]
                arm_scene_rows[arm].append(
                    {
                        "token": tok,
                        "session": entry["session"],
                        "pdms": float(scores.mean() * 100.0),
                        "invalid": float((comps[:, :4].prod(-1) == 0).mean()),
                        "collision_fail": float((comps[:, 0] < 1.0).mean()),
                        "dac_fail": float((comps[:, 1] < 1.0).mean()),
                        "dir_fail": float((comps[:, 2] < 1.0).mean()),
                        "progress": float(comps[:, 4].mean()),
                        "ttc": float(comps[:, 5].mean()),
                        "comfort": float(comps[:, 7].mean()),
                    }
                )

    base_by_tok = {r["token"]: r for r in arm_scene_rows["orig_orig_orig"]}
    factorial_summary: Dict[str, Any] = {}
    for arm in arms:
        rows = arm_scene_rows[arm]
        d_pdms = [r["pdms"] - base_by_tok[r["token"]]["pdms"] for r in rows]
        d_inv = [r["invalid"] - base_by_tok[r["token"]]["invalid"] for r in rows]
        sess = [r["session"] for r in rows]
        ci = _paired_session_bootstrap(d_pdms, sess)
        factorial_summary[arm] = {
            "pdms": float(np.mean([r["pdms"] for r in rows])),
            "delta_pdms": float(np.mean(d_pdms)),
            "session_ci95": ci,
            "invalid_pct": float(np.mean([r["invalid"] for r in rows]) * 100.0),
            "delta_invalid_pp": float(np.mean(d_inv) * 100.0),
            "collision_fail_pct": float(np.mean([r["collision_fail"] for r in rows]) * 100.0),
            "dac_fail_pct": float(np.mean([r["dac_fail"] for r in rows]) * 100.0),
            "wins": int(sum(v > 1e-4 for v in d_pdms)),
            "ties": int(sum(abs(v) <= 1e-4 for v in d_pdms)),
            "losses": int(sum(v < -1e-4 for v in d_pdms)),
        }

    # --- Exp 2: Iteration-by-Iteration Goodhart & Centroid-Collapse Curve ---
    iter_records: Dict[str, List[Dict[str, Any]]] = {"orig": [], "method": []}
    for entry in entries:
        tok = entry["token"]
        tp = args.output_dir / "oracle_traces" / f"{tok}.npz"
        if not tp.exists():
            continue
        with np.load(tp) as tz:
            meta = json.loads(str(tz["meta_json"]))
            oracle = tz["oracle"]
            comps = tz["components"]
            trajs = tz["trajectories"]
            nat_xy = tz["native_proposals"][:, :, :2]  # (64, T, 2)
            # Distance to nearest native proposal for every trace trajectory
            tr_xy = trajs[:, :, :2]
            nat_dists = np.linalg.norm(tr_xy[:, None, :, :] - nat_xy[None, :, :, :], axis=-1).mean(-1).min(-1)
            inv_flags = (comps[:, :4].prod(-1) == 0).astype(np.float64)

            for mkey in ("orig", "method"):
                by_iter: Dict[int, Dict[str, Any]] = {}
                for i, m in enumerate(meta):
                    if m["method"] != mkey:
                        continue
                    it = int(m["iter"])
                    slot = by_iter.setdefault(it, {"elites": [], "centroid": None, "anchor": None, "cem_mean": None})
                    role = m["role"]
                    rec_item = {
                        "oracle": float(oracle[i] * 100.0),
                        "invalid": float(inv_flags[i]),
                        "nat_dist": float(nat_dists[i]),
                        **m,
                    }
                    if role == "elite":
                        slot["elites"].append(rec_item)
                    else:
                        slot[role] = rec_item

                for it, slot in sorted(by_iter.items()):
                    if it == 0 and slot["anchor"] is not None:
                        iter_records[mkey].append(
                            {
                                "token": tok,
                                "iter": 0,
                                "elite_oracle_mean": slot["anchor"]["oracle"],
                                "elite_invalid_rate": slot["anchor"]["invalid"],
                                "centroid_oracle_pdms": slot["anchor"]["oracle"],
                                "centroid_invalid": slot["anchor"]["invalid"],
                                "centroid_collapse_gap": 0.0,
                                "elite_dispersion_m": 0.0,
                                "elite_native_dist_m": slot["anchor"]["nat_dist"],
                            }
                        )
                    elif it == 6 and slot["cem_mean"] is not None:
                        iter_records[mkey].append(
                            {
                                "token": tok,
                                "iter": 6,
                                "elite_oracle_mean": slot["cem_mean"]["oracle"],
                                "elite_invalid_rate": slot["cem_mean"]["invalid"],
                                "centroid_oracle_pdms": slot["cem_mean"]["oracle"],
                                "centroid_invalid": slot["cem_mean"]["invalid"],
                                "centroid_collapse_gap": 0.0,
                                "elite_dispersion_m": 0.0,
                                "elite_native_dist_m": slot["cem_mean"]["nat_dist"],
                            }
                        )
                    elif slot["elites"]:
                        e_oracles = [e["oracle"] for e in slot["elites"]]
                        e_invs = [e["invalid"] for e in slot["elites"]]
                        e_preds = [e["pred_score"] for e in slot["elites"]]
                        e_dists = [e["nat_dist"] for e in slot["elites"]]
                        e_mean = float(np.mean(e_oracles))
                        c_item = slot["centroid"]
                        c_pdms = c_item["oracle"] if c_item else float("nan")
                        c_inv = c_item["invalid"] if c_item else float("nan")
                        disp = c_item.get("dispersion_m", float("nan")) if c_item else float("nan")
                        iter_records[mkey].append(
                            {
                                "token": tok,
                                "iter": it,
                                "elite_pred_mean": float(np.mean(e_preds)),
                                "elite_oracle_mean": e_mean,
                                "elite_invalid_rate": float(np.mean(e_invs)),
                                "centroid_oracle_pdms": c_pdms,
                                "centroid_invalid": c_inv,
                                "centroid_collapse_gap": float(e_mean - c_pdms) if math.isfinite(c_pdms) else float("nan"),
                                "elite_dispersion_m": float(disp),
                                "elite_native_dist_m": float(np.mean(e_dists)),
                            }
                        )

    goodhart_curves = {
        "orig": summarize_cem_trace_iterations(iter_records["orig"]),
        "method": summarize_cem_trace_iterations(iter_records["method"]),
    }

    # --- Exp 4: Bank Proxy Metrics (Legacy + CEM-Aligned) vs True E2E CEM Δ ---
    delta_metric_rows: List[Dict[str, float]] = []
    e2e_deltas_pdms: List[float] = []
    e2e_deltas_inv: List[float] = []
    scene_dossiers: List[Dict[str, Any]] = []

    full_by_tok = {r["token"]: r for r in arm_scene_rows[full_arm]}
    anchor_arm = "A_orig_orig" if args.mode == "algo_a" else "isp_anchor_only"
    cem_arm = "orig_A_orig" if args.mode == "algo_a" else "isp_cem_only"
    vote_arm = "orig_orig_A" if args.mode == "algo_a" else "isp_vote_only"
    anchor_by_tok = {r["token"]: r for r in arm_scene_rows[anchor_arm]}
    cem_by_tok = {r["token"]: r for r in arm_scene_rows[cem_arm]}
    vote_by_tok = {r["token"]: r for r in arm_scene_rows[vote_arm]}

    for entry in entries:
        tok = entry["token"]
        bs_path = args.output_dir / "bank_scores" / f"{tok}.npz"
        if not bs_path.exists():
            continue
        if args.mode == "algo_a":
            bank_path = Path(entry["bank"])
            oracle_path = Path(entry["oracle"])
        else:
            bank_path = SHARED_BANK_RUN_DIR / "candidate_bank" / f"{tok}.npz"
            oracle_path = SHARED_BANK_RUN_DIR / "oracle" / entry["split"] / f"{tok}.npz"
            if not oracle_path.exists():
                oracle_path = SHARED_BANK_RUN_DIR / "oracle" / f"{tok}.npz"

        with np.load(bank_path) as bank, np.load(oracle_path) as orc, np.load(bs_path) as bs:
            m_orig = compute_cem_aligned_bank_metrics(
                scores_np=bs["orig_scores"],
                oracle_np=orc["oracle"],
                comp_np=orc["components"],
                sources=bank["sources"],
                trajectories_np=bank["trajectories"],
                native_distance_np=bank["native_distance"] if "native_distance" in bank else None,
                comfort_costs_np=bs["comfort_cost"] if "comfort_cost" in bs else None,
            )
            m_meth = compute_cem_aligned_bank_metrics(
                scores_np=bs["method_scores"],
                oracle_np=orc["oracle"],
                comp_np=orc["components"],
                sources=bank["sources"],
                trajectories_np=bank["trajectories"],
                native_distance_np=bank["native_distance"] if "native_distance" in bank else None,
                comfort_costs_np=bs["comfort_cost"] if "comfort_cost" in bs else None,
                clean_scores_np=bs["orig_scores"],
            )

        delta_row = {}
        for k, v in m_meth.items():
            if k in m_orig and math.isfinite(v) and math.isfinite(m_orig[k]):
                delta_row[k] = float(v - m_orig[k])
            elif k in ("score_std_ratio_vs_clean", "ooc_score_std_ratio_vs_clean", "invalid_ooc_z_inflation"):
                delta_row[k] = float(v)

        e2e_d = full_by_tok[tok]["pdms"] - base_by_tok[tok]["pdms"]
        e2e_i = full_by_tok[tok]["invalid"] - base_by_tok[tok]["invalid"]
        delta_metric_rows.append(delta_row)
        e2e_deltas_pdms.append(e2e_d)
        e2e_deltas_inv.append(e2e_i)

        # Root-cause attribution for this scene
        d_anchor = anchor_by_tok[tok]["pdms"] - base_by_tok[tok]["pdms"]
        d_cem = cem_by_tok[tok]["pdms"] - base_by_tok[tok]["pdms"]
        d_vote = vote_by_tok[tok]["pdms"] - base_by_tok[tok]["pdms"]
        stage_causes = [("anchor_shift", d_anchor), ("cem_search_shift", d_cem), ("vote_flip", d_vote)]
        worst_stage = min(stage_causes, key=lambda kv: kv[1])[0] if e2e_d < -1e-4 else "none"
        scene_dossiers.append(
            {
                "token": tok,
                "session": entry["session"],
                "e2e_orig_pdms": base_by_tok[tok]["pdms"],
                "e2e_method_pdms": full_by_tok[tok]["pdms"],
                "e2e_delta_pdms": e2e_d,
                "e2e_delta_invalid": e2e_i,
                "e2e_delta_collision": full_by_tok[tok]["collision_fail"] - base_by_tok[tok]["collision_fail"],
                "e2e_delta_dac": full_by_tok[tok]["dac_fail"] - base_by_tok[tok]["dac_fail"],
                "stage_delta_anchor": d_anchor,
                "stage_delta_cem": d_cem,
                "stage_delta_vote": d_vote,
                "primary_culprit_stage": worst_stage,
                "bank_delta_quality_ooc_pp": delta_row.get("quality_ooc_acc", float("nan")) * 100.0,
                "bank_delta_top1_pdms": delta_row.get("selected_oracle_pdms", float("nan")),
                "bank_delta_elite8_pdms": delta_row.get("elite_top8_mean_pdms", float("nan")),
                "bank_delta_elite8_invalid": delta_row.get("elite_top8_invalid_rate", float("nan")),
                "bank_delta_centroid_collapse": delta_row.get("elite_centroid_collapse_gap", float("nan")),
                "bank_delta_comfort_top1_pdms": delta_row.get("comfort_adj_top1_pdms", float("nan")),
                "invalid_ooc_z_inflation": delta_row.get("invalid_ooc_z_inflation", float("nan")),
            }
        )

    metric_ranking = evaluate_metric_predictiveness(
        delta_metric_rows=delta_metric_rows,
        e2e_delta_pdms=e2e_deltas_pdms,
        e2e_delta_invalid=e2e_deltas_inv,
    )
    scene_dossiers.sort(key=lambda r: r["e2e_delta_pdms"])
    worst_10 = scene_dossiers[:10]

    # Meta stats (vote flips, anchor flips)
    meta_path = args.output_dir / "diagnostics_meta.jsonl"
    meta_summary: Dict[str, Any] = {}
    if meta_path.exists():
        mrows = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
        if mrows:
            meta_summary = {
                "n_evals": len(mrows),
                "use_cem_orig_rate": float(np.mean([r["use_cem_orig"] for r in mrows])),
                "use_cem_method_rate": float(np.mean([r["use_cem_A"] for r in mrows])),
                "use_cem_flip_rate": float(np.mean([r["use_cem_flipped"] for r in mrows])),
                "anchor_flip_rate": float(
                    np.mean([r["anchor_flipped"] for r in mrows if "anchor_flipped" in r])
                )
                if any("anchor_flipped" in r for r in mrows)
                else float("nan"),
            }

    summary = {
        "protocol": protocol,
        "meta_summary": meta_summary,
        "factorial_ablation": factorial_summary,
        "goodhart_curves": goodhart_curves,
        "metric_predictiveness": metric_ranking,
        "worst_10_regressions": worst_10,
    }
    dump_json(args.output_dir / "diagnosis_summary.json", summary)

    # Render clean Markdown Report
    md: List[str] = [
        f"# In-Bank vs. End-to-End CEM Gap Diagnosis ({args.mode} / {args.split})",
        "",
        f"Scenes: **{len(entries)}** | Seeds: `{seeds}` | Full Arm: `{full_arm}` vs `orig_orig_orig`",
        "",
        "## 1. Exp 1 & 3 — Stage-Swap Factorial & Scale Calibration Ablation",
        "",
        "| Arm | E2E PDMS ↑ | Δ PDMS | Session CI95 | Invalid % ↓ | Δ Invalid (pp) | Coll Fail % | DAC Fail % | W/T/L |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm in arms:
        v = factorial_summary[arm]
        lo, hi = v["session_ci95"]
        md.append(
            f"| `{arm}` | {v['pdms']:.3f} | {v['delta_pdms']:+.3f} | [{lo:+.3f}, {hi:+.3f}] "
            f"| {v['invalid_pct']:.2f}% | {v['delta_invalid_pp']:+.2f} | {v['collision_fail_pct']:.2f}% "
            f"| {v['dac_fail_pct']:.2f}% | {v['wins']}/{v['ties']}/{v['losses']} |"
        )

    md += [
        "",
        "## 2. Exp 2 — Iteration-by-Iteration CEM Goodhart & Centroid-Collapse Audit",
        "",
        "| Iter | Orig Elite PDMS | Method Elite PDMS | Orig Elite Inv% | Method Elite Inv% | Orig Centroid Collapse | Method Centroid Collapse | Method Native Dist (m) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    orig_by_it = {int(r["iter"]): r for r in goodhart_curves["orig"]}
    meth_by_it = {int(r["iter"]): r for r in goodhart_curves["method"]}
    for it in sorted(set(orig_by_it) | set(meth_by_it)):
        o = orig_by_it.get(it, {})
        m = meth_by_it.get(it, {})
        md.append(
            f"| {it} | {o.get('elite_oracle_mean', float('nan')):.2f} | {m.get('elite_oracle_mean', float('nan')):.2f} "
            f"| {o.get('elite_invalid_rate', float('nan')) * 100:.2f}% | {m.get('elite_invalid_rate', float('nan')) * 100:.2f}% "
            f"| {o.get('centroid_collapse_gap', float('nan')):+.2f} | {m.get('centroid_collapse_gap', float('nan')):+.2f} "
            f"| {m.get('elite_native_dist_m', float('nan')):.2f} |"
        )

    md += [
        "",
        "## 3. Exp 4 — Metric Sufficiency: Legacy Bank vs. CEM-Aligned Proxy Predictiveness",
        "",
        "| Metric | Family | Spearman ρ vs E2E ΔPDMS | Sign-Agree | Regress Flag AUROC | ρ vs Safety | False-Optimism Trap? |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in metric_ranking:
        md.append(
            f"| `{r['metric']}` | {r['family']} | {r['spearman_vs_e2e_pdms']:+.3f} "
            f"| {r['sign_agreement_rate'] * 100:.1f}% | {r['regression_flag_auroc']:.3f} "
            f"| {r['spearman_vs_e2e_safety']:+.3f} | {'⚠️ YES' if r['false_optimism_trap'] else 'no'} |"
        )

    md += [
        "",
        "## 4. Top-10 Worst E2E CEM Regression Scenes (Root-Cause Dossier)",
        "",
        "| Token | E2E ΔPDMS | E2E ΔInv | Culprit Stage | Bank ΔQual (pp) | Bank ΔTop1 | Bank ΔElite8 | Bank ΔElite8 Inv | Centroid Collapse Δ |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for d in worst_10:
        md.append(
            f"| `{d['token'][:12]}` | {d['e2e_delta_pdms']:+.2f} | {d['e2e_delta_invalid']:+.2f} "
            f"| `{d['primary_culprit_stage']}` | {d['bank_delta_quality_ooc_pp']:+.2f} "
            f"| {d['bank_delta_top1_pdms']:+.2f} | {d['bank_delta_elite8_pdms']:+.2f} "
            f"| {d['bank_delta_elite8_invalid']:+.2f} | {d['bank_delta_centroid_collapse']:+.2f} |"
        )

    report_path = args.output_dir / "CEM_GAP_DIAGNOSIS.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"Wrote diagnosis report: {report_path}", flush=True)

    # Optional W&B logging
    if args.wandb_project:
        run = init_wandb_run(
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run_name or f"cem_gap_diag_{args.mode}_{args.split}",
            group=args.wandb_group or "cem_gap_diagnosis",
            tags=["cem_gap_diagnosis", args.mode, args.split],
            config=protocol,
        )
        if run is not None:
            import wandb

            flat_log: Dict[str, Any] = {}
            for arm, v in factorial_summary.items():
                flat_log[f"factorial/{arm}/pdms"] = v["pdms"]
                flat_log[f"factorial/{arm}/delta_pdms"] = v["delta_pdms"]
                flat_log[f"factorial/{arm}/invalid_pct"] = v["invalid_pct"]
                flat_log[f"factorial/{arm}/delta_invalid_pp"] = v["delta_invalid_pp"]
            for k, v in meta_summary.items():
                if isinstance(v, (int, float)) and math.isfinite(v):
                    flat_log[f"meta/{k}"] = v
            wandb.log(flat_log)

            # Log iteration curves
            for it in sorted(set(orig_by_it) | set(meth_by_it)):
                o, m = orig_by_it.get(it, {}), meth_by_it.get(it, {})
                wandb.log(
                    {
                        "cem_iter": it,
                        "iter_curve/orig_elite_pdms": o.get("elite_oracle_mean", float("nan")),
                        "iter_curve/method_elite_pdms": m.get("elite_oracle_mean", float("nan")),
                        "iter_curve/orig_elite_invalid_pct": o.get("elite_invalid_rate", float("nan")) * 100.0,
                        "iter_curve/method_elite_invalid_pct": m.get("elite_invalid_rate", float("nan")) * 100.0,
                        "iter_curve/orig_centroid_collapse": o.get("centroid_collapse_gap", float("nan")),
                        "iter_curve/method_centroid_collapse": m.get("centroid_collapse_gap", float("nan")),
                        "iter_curve/method_native_dist_m": m.get("elite_native_dist_m", float("nan")),
                    }
                )

            if metric_ranking:
                cols = list(metric_ranking[0].keys())
                wandb.log(
                    {
                        "metric_predictiveness_table": wandb.Table(
                            columns=cols, data=[[r[c] for c in cols] for r in metric_ranking]
                        )
                    }
                )
            if worst_10:
                cols_w = list(worst_10[0].keys())
                wandb.log(
                    {
                        "worst_regressions_table": wandb.Table(
                            columns=cols_w, data=[[r[c] for c in cols_w] for r in worst_10]
                        )
                    }
                )
            run.finish()


# ---------------------------------------------------------------------------
# Phase 4 (Optional Zero-GPU): Offline Bank-vs-E2E Correlation on Existing Run
# ---------------------------------------------------------------------------


def run_offline_bank_audit(args: argparse.Namespace) -> None:
    """Zero-GPU audit: correlate legacy + CEM-aligned bank metrics with existing E2E results.json."""
    import numpy as np
    import torch

    from algorithm_a_runtime import Adapter
    from src.cv_algorithms.cem_gap_metrics import (
        compute_cem_aligned_bank_metrics,
        evaluate_metric_predictiveness,
    )
    from src.cv_algorithms.trajectory_reranker import numeric_features

    e2e_path = args.existing_e2e_results or (args.algo_a_run / "e2e_test/results.json")
    cfg_path = args.candidate_file or (args.algo_a_run / "final_config.json")
    e2e = json.loads(e2e_path.read_text())
    config = json.loads(cfg_path.read_text())
    method_name = config["name"]
    adapter = Adapter(config, device="cpu")

    per_scene = e2e["per_scene"]
    orig_e2e = {r["token"]: r for r in per_scene if r["method"] == "original"}
    meth_e2e = {r["token"]: r for r in per_scene if r["method"] == method_name}
    entries = load_entries("algo_a", args.split, args.algo_a_run, args.max_scenes)

    delta_rows, y_pdms, y_inv = [], [], []
    for row in entries:
        tok = row["token"]
        if tok not in orig_e2e or tok not in meth_e2e:
            continue
        with (
            np.load(row["bank"]) as bank,
            np.load(row["oracle"]) as orc,
            np.load(args.algo_a_run / "features" / f"{tok}.npz") as feat,
        ):
            keep = np.isfinite(orc["oracle"])
            orig_s = torch.from_numpy(feat["baseline"][keep]).float()
            native = torch.from_numpy(bank["sources"][keep] == "native")
            tr = torch.from_numpy(bank["trajectories"][keep]).float()
            num = numeric_features(
                tr,
                torch.from_numpy(bank["ego"][-1]).float(),
                orig_s,
                torch.from_numpy(feat["logits"][keep]).float(),
            )
            pred = adapter.predict(
                num,
                torch.from_numpy(feat["global_features"]).float(),
                torch.from_numpy(feat["local_features"][keep]).float(),
            )
            score_a = adapter.blend(orig_s, pred, orig_s[native], pred[native]).numpy()
            m_o = compute_cem_aligned_bank_metrics(
                orig_s.numpy(),
                orc["oracle"][keep],
                orc["components"][keep],
                bank["sources"][keep],
                trajectories_np=bank["trajectories"][keep],
                native_distance_np=bank["native_distance"][keep] if "native_distance" in bank else None,
            )
            m_a = compute_cem_aligned_bank_metrics(
                score_a,
                orc["oracle"][keep],
                orc["components"][keep],
                bank["sources"][keep],
                trajectories_np=bank["trajectories"][keep],
                native_distance_np=bank["native_distance"][keep] if "native_distance" in bank else None,
                clean_scores_np=orig_s.numpy(),
            )
        delta_rows.append({k: m_a[k] - m_o[k] for k in m_o if k in m_a})
        y_pdms.append((meth_e2e[tok]["pdms"] - orig_e2e[tok]["pdms"]) * 100.0)
        y_inv.append(meth_e2e[tok]["invalid"] - orig_e2e[tok]["invalid"])

    ranking = evaluate_metric_predictiveness(delta_rows, y_pdms, y_inv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dump_json(args.output_dir / "offline_metric_predictiveness.json", {"n_scenes": len(delta_rows), "ranking": ranking})
    print(json.dumps(ranking[:12], indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("algo_a", "adaptive_isp"), default="algo_a")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--phase", choices=("all", "predict", "oracle", "analyze", "offline_bank"), default="all")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--algo-a-run", type=Path, default=ROOT / "runs/algorithm_a_20261225")
    p.add_argument("--candidate-file", type=Path, default=None)
    p.add_argument("--existing-e2e-results", type=Path, default=None)
    p.add_argument("--isp-checkpoint", type=Path, default=None)
    p.add_argument("--isp-per-camera", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--max-scenes", type=int, default=0, help="Limit scenes for fast smoke test (0=all)")
    p.add_argument("--oracle-workers", type=int, default=2)
    p.add_argument("--reserve-gpu", action="store_true")
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.phase == "offline_bank":
        run_offline_bank_audit(args)
        return
    if args.phase == "predict":
        if args.mode == "algo_a":
            predict_algo_a(args)
        else:
            predict_adaptive_isp(args)
        return
    if args.phase == "oracle":
        run_oracle(args)
        return
    if args.phase == "analyze":
        run_analyze(args)
        return

    # `--phase all`: isolate DrivoR predict, NAVSIM oracle, and analysis in separate subprocesses
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--mode",
        args.mode,
        "--split",
        args.split,
        "--output-dir",
        str(args.output_dir),
        "--algo-a-run",
        str(args.algo_a_run),
        "--oracle-workers",
        str(args.oracle_workers),
        "--max-scenes",
        str(args.max_scenes),
        "--seeds",
        *[str(s) for s in args.seeds],
    ]
    if args.candidate_file:
        base_cmd += ["--candidate-file", str(args.candidate_file)]
    if args.isp_checkpoint:
        base_cmd += ["--isp-checkpoint", str(args.isp_checkpoint)]
    if args.isp_per_camera:
        base_cmd += ["--isp-per-camera"]
    if args.reserve_gpu:
        base_cmd += ["--reserve-gpu"]
    if args.wandb_project:
        base_cmd += ["--wandb-project", args.wandb_project]
    if args.wandb_entity:
        base_cmd += ["--wandb-entity", args.wandb_entity]
    if args.wandb_run_name:
        base_cmd += ["--wandb-run-name", args.wandb_run_name]
    if args.wandb_group:
        base_cmd += ["--wandb-group", args.wandb_group]

    with (args.output_dir / "pipeline.log").open("w", buffering=1) as log:
        for ph in ("predict", "oracle", "analyze"):
            print(f"=== START PHASE: {ph} ({args.mode}/{args.split}) ===", flush=True)
            subprocess.run([*base_cmd, "--phase", ph], stdout=log, stderr=subprocess.STDOUT, check=True, timeout=7200)
    print(f"=== COMPLETED CEM GAP DIAGNOSIS: {args.output_dir / 'CEM_GAP_DIAGNOSIS.md'} ===", flush=True)


if __name__ == "__main__":
    main()
