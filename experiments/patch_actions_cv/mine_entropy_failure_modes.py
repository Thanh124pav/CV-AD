"""Entropy-Guided Branching Rollout, Long-Term Metrics, & Failure-Mode Dataset Miner.

Directly investigates:
  1. Failure-Mode Mining without combinatorial blowup:
     - Groups scenes chronologically inside each recording log.
     - Measures composite decision entropy at every frame (scorer softmax entropy
       + top-K multi-modal spatial dispersion + orig-vs-A JS divergence).
     - Branches ONLY at high-entropy frames (top `--entropy-top-pct`, capped at
       `--max-branches-per-log` per log).
     - At each branch frame, picks top-K spatially diverse trajectories via greedy
       NMS (e.g. K=4 distinct maneuvers), runs paired CEM rollouts initialized
       from every branch under both `orig` and `Algorithm A`, and evaluates them
       with official NAVSIM PDMS.
  2. Long-Term Horizon Evaluation (`long_term_pairwise_ranking`, `long_term_top1_regret`):
     - Connects each branch at frame `t` to subsequent chronological frames
       `t+1 .. t+H-1` within the same log by matching continuation kinematics &
       horizon-consistent future trajectories, computing discounted cumulative
       long-term PDMS & survival rate alongside single-step PDMS.
  3. Structured Failure-Mode Dataset Export (+ optional W&B Dataset Artifact):
     - Mines BOTH:
       (a) Branch-Level Ranking-vs-E2E Inversions: `score(b1) > score(b2)` yet
           `E2E_rollout_PDMS(b1) < E2E_rollout_PDMS(b2) - min_gap` (or `b1` invalid).
       (b) Method-Level Ranking-vs-E2E Inversions: `Algorithm A` raises in-bank
           ranking quality (`Δquality_ooc_acc > 0`) yet hurts E2E CEM rollout PDMS!
     - Auto-tags root-cause taxonomy (`invalid_tail_leakage`,
       `multimodal_centroid_collapse`, `goodhart_cem_drift`,
       `long_term_horizon_myopia`, `comfort_scale_flip`, `anchor_misdirection`).
     - Saves `failure_mode_dataset/manifest.jsonl`, per-sample `.npz`,
       `failure_taxonomy.json`, `FAILURE_MODES_REPORT.md`, and logs to W&B!
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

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


def select_diverse_topk_branches(
    scores_orig: Any,
    scores_method: Any,
    trajectories: Any,
    k: int = 4,
    min_l2_m: float = 0.75,
) -> Tuple[List[int], List[str]]:
    """Select K spatially diverse top-scored trajectories spanning both `orig` and `method` modes."""
    import numpy as np

    tr_xy = np.asarray(trajectories[:, :, :2], dtype=np.float64)
    o_order = np.argsort(-np.asarray(scores_orig), kind="mergesort").tolist()
    m_order = np.argsort(-np.asarray(scores_method), kind="mergesort").tolist()

    # Interleave top candidates from orig and method so both top-1s are always represented
    interleaved: List[Tuple[int, str]] = []
    seen = set()
    for oi, mi in zip(o_order[:32], m_order[:32]):
        if oi not in seen:
            interleaved.append((oi, "orig_top"))
            seen.add(oi)
        if mi not in seen:
            interleaved.append((mi, "method_top"))
            seen.add(mi)

    picked: List[int] = []
    picked_tags: List[str] = []
    for idx, tag in interleaved:
        if len(picked) >= k:
            break
        if not picked:
            picked.append(idx)
            picked_tags.append(tag)
            continue
        dists = [float(np.linalg.norm(tr_xy[idx] - tr_xy[p], axis=-1).mean()) for p in picked]
        if min(dists) >= min_l2_m:
            picked.append(idx)
            picked_tags.append(tag)

    # Backfill if scene is very tight laterally
    for idx, tag in interleaved:
        if len(picked) >= k:
            break
        if idx not in picked:
            picked.append(idx)
            picked_tags.append(tag + "_backfill")
    return picked, picked_tags


def _group_chronological_logs(entries: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group scenes by recording log in chronological order (using frame index if available)."""
    by_log: Dict[str, List[Dict[str, Any]]] = {}
    for pos, row in enumerate(entries):
        by_log.setdefault(row["log"], []).append({**row, "_manifest_pos": pos})
    for log_name, rows in by_log.items():
        rows.sort(key=lambda r: (int(r.get("index", r["_manifest_pos"])), r["token"]))
    return by_log


# ---------------------------------------------------------------------------
# Phase 1: Entropy Gating + Branching CEM Rollouts on GPU
# ---------------------------------------------------------------------------


def run_mine_gpu(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from algorithm_a_runtime import Adapter
    from run_algo_a_zoo_e2e_sweep import safe_reserve_vram
    from src.cv_algorithms.cem_gap_metrics import compute_scene_decision_entropy
    from src.cv_algorithms.trajectory_reranker import numeric_features
    from src.utils.paths import add_experiment_paths

    add_experiment_paths(ROOT)
    from build_bank import corridor_weights, dcs, load_model, pooled_features
    from navsim.agents.utils import cem_utils as cu

    torch.set_num_threads(4)
    safe_reserve_vram(torch, target_frac=args.target_vram_frac)

    cfg_path = args.candidate_file or (args.algo_a_run / "final_config.json")
    config = json.loads(cfg_path.read_text())
    adapter = Adapter(config, device="cuda")

    all_entries = [
        r for r in json.loads((args.algo_a_run / "manifest.json").read_text())["scenes"] if r["split"] == args.split
    ]
    if args.max_scenes > 0:
        all_entries = all_entries[: args.max_scenes]

    # Step 1A: Fast entropy screening across all frames using cached bank/features (no combinatorial blowup!)
    print(f"[ENTROPY_MINER] Screening decision entropy across {len(all_entries)} {args.split} frames...", flush=True)
    entropy_rows: List[Dict[str, Any]] = []
    for row in all_entries:
        tok = row["token"]
        feat_path = args.algo_a_run / "features" / f"{tok}.npz"
        with np.load(row["bank"]) as bank, np.load(feat_path) as feat:
            orig_s = torch.from_numpy(feat["baseline"]).float()
            nat_mask = torch.from_numpy(bank["sources"] == "native")
            tr = torch.from_numpy(bank["trajectories"]).float()
            num = numeric_features(
                tr,
                torch.from_numpy(bank["ego"][-1]).float(),
                orig_s,
                torch.from_numpy(feat["logits"]).float(),
            )
            pred = adapter.predict(
                num,
                torch.from_numpy(feat["global_features"]).float(),
                torch.from_numpy(feat["local_features"]).float(),
            )
            meth_s = adapter.blend(orig_s, pred, orig_s[nat_mask], pred[nat_mask]).cpu().numpy()
            ent = compute_scene_decision_entropy(
                orig_scores=orig_s.numpy(),
                trajectories=bank["trajectories"],
                method_scores=meth_s,
                top_k=8,
            )
        entropy_rows.append(
            {
                "token": tok,
                "log": row["log"],
                "session": row["session"],
                **ent,
            }
        )

    # Select ONLY top-entropy frames (capped per log to avoid combinatorial blowup!)
    ent_by_tok = {r["token"]: r for r in entropy_rows}
    all_comp_ent = np.array([r["composite_entropy"] for r in entropy_rows], dtype=np.float64)
    ent_threshold = float(np.percentile(all_comp_ent, 100.0 * (1.0 - args.entropy_top_pct)))

    by_log = _group_chronological_logs(all_entries)
    selected_entries: List[Dict[str, Any]] = []
    for log_name, log_rows in by_log.items():
        # Candidate high-entropy frames in this log
        hi = [r for r in log_rows if ent_by_tok[r["token"]]["composite_entropy"] >= ent_threshold]
        hi.sort(key=lambda r: -ent_by_tok[r["token"]]["composite_entropy"])
        selected_entries.extend(hi[: args.max_branches_per_log])

    # Keep deterministic order
    selected_tokens = {r["token"] for r in selected_entries}
    print(
        f"[ENTROPY_MINER] Gated {len(selected_entries)}/{len(all_entries)} high-entropy branch frames "
        f"(threshold={ent_threshold:.3f}, top {args.entropy_top_pct*100:.0f}%, max {args.max_branches_per_log}/log)",
        flush=True,
    )

    dump_json(
        args.output_dir / "entropy_screening.json",
        {
            "split": args.split,
            "candidate": config,
            "n_total_frames": len(all_entries),
            "n_branch_frames": len(selected_entries),
            "entropy_top_pct": args.entropy_top_pct,
            "entropy_threshold": ent_threshold,
            "branch_k": args.branch_k,
            "horizon_steps": args.horizon_steps,
            "frames": entropy_rows,
            "selected_tokens": sorted(selected_tokens),
        },
    )

    # Step 1B: Run GPU Branching CEM Rollouts on the high-entropy frames
    model = load_model().eval().requires_grad_(False)
    capture: Dict[str, Any] = {}
    h_s = model.scorer.register_forward_hook(lambda m, a, o: capture.update(o[0]))
    h_m = model.image_backbone.register_forward_hook(lambda m, a, o: capture.update(memory=o))
    vit = model.image_backbone.model.lora_vit

    def patch_hook(m: Any, a: Any, o: Any) -> None:
        y = F.layer_norm(o, (o.shape[-1],))
        gh, gw = vit.patch_embed.grid_size
        z = y[:, 16 + vit.num_prefix_tokens :].reshape(4, gh, gw, -1).permute(0, 3, 1, 2)
        capture["patches"] = F.adaptive_avg_pool2d(z, (12, 21)).flatten(2).transpose(1, 2)

    h_p = vit.blocks[-1].register_forward_hook(patch_hook)
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    branch_dir = args.output_dir / "branches"
    branch_dir.mkdir(parents=True, exist_ok=True)

    for idx, entry in enumerate(selected_entries):
        tok = entry["token"]
        bank = np.load(entry["bank"])
        raw = np.stack(
            [
                np.asarray(Image.open(entry["images"][c]).convert("RGB").resize((1148, 672)))
                .copy()
                .transpose(2, 0, 1)
                for c in CAMS
            ]
        )
        image = ((torch.from_numpy(raw).float() / 255.0 - mean) / std)[None].cuda()
        ego = torch.from_numpy(bank["ego"]).float()[None].cuda()

        with torch.inference_mode():
            nat_out = model({"image": image, "ego_status": ego})
            native = nat_out["proposals"]
            memory = capture["memory"]
            patches = capture["patches"]
            global_feat = patches.flatten(0, 1).float().mean(0)
            ego_token = model.hist_encoding(ego[:, -1])[:, None]
            speed, pa, pw = dcs._boundary_from_ego_status(ego, 0.5)

            def score_pair(tr: torch.Tensor):
                b = model._score_trajectories(tr, memory, ego_token)[0]
                lg = torch.stack([capture[k][0] for k in SCORE_KEYS], -1)
                nm = numeric_features(tr[0], ego[0, -1], b, lg)
                if adapter.needs_local:
                    ww = corridor_weights(tr[0], bank["ks"], bank["rts"])
                    _, lc, _ = pooled_features(patches, ww)
                else:
                    lc = torch.zeros((len(b), 384), device="cuda")
                pr = adapter.predict(nm, global_feat, lc)
                return b, pr

            nat_base, nat_pred = score_pair(native)
            nat_score_a = adapter.blend(nat_base, nat_pred, nat_base, nat_pred)

            # Pick K spatially diverse top branches from the 64 native proposals
            branch_ids, branch_tags = select_diverse_topk_branches(
                nat_base.cpu().numpy(),
                nat_score_a.cpu().numpy(),
                native[0].cpu().numpy(),
                k=args.branch_k,
                min_l2_m=0.75,
            )

            score_orig = lambda tr: model._score_trajectories(tr, memory, ego_token)

            def score_a(tr: torch.Tensor) -> torch.Tensor:
                b, p = score_pair(tr)
                return adapter.blend(b, p, nat_base, nat_pred)[None]

            # Save bank scores for method-level ranking-vs-E2E inversion check
            bank_tr = torch.from_numpy(bank["trajectories"]).float()[None].cuda()
            bank_b, bank_p = score_pair(bank_tr)
            is_nat_b = torch.from_numpy(bank["sources"] == "native").cuda()
            bank_a = adapter.blend(bank_b, bank_p, bank_b[is_nat_b], bank_p[is_nat_b])
            bank_comfort = cu.comfort_cost_from_traj(bank_tr, speed, pa, pw, 0.5)[0]

            # Run paired CEM rollouts initialized from EVERY selected branch b in 0..K-1
            names: List[str] = []
            trajs: List[np.ndarray] = []
            branch_init_orig_scores: List[float] = []
            branch_init_a_scores: List[float] = []

            for b_rank, b_idx in enumerate(branch_ids):
                init_tr = native[0, b_idx][None]
                branch_init_orig_scores.append(float(nat_base[b_idx].item()))
                branch_init_a_scores.append(float(nat_score_a[b_idx].item()))
                # Store raw branch proposal itself
                names.append(f"branch{b_rank}_raw")
                trajs.append(init_tr[0].cpu().numpy().astype(np.float32))

                for m_tag, s_fn in [("orig", score_orig), ("method", score_a)]:
                    torch.manual_seed(args.seed)
                    torch.cuda.manual_seed_all(args.seed)
                    cem, cs, _ = cu.cem_optimize(
                        s_fn,
                        native,
                        speed,
                        pa,
                        pw,
                        init_traj=init_tr,
                        num_iterations=5,
                        num_samples=64,
                        num_elites=8,
                        dt=0.5,
                        comfort_weight=0.05,
                        anchor_weight=0.5,
                    )
                    anc_sc = (
                        s_fn(init_tr[:, None]).squeeze(1)
                        - 0.05 * cu.comfort_cost_from_traj(init_tr[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )
                    chosen = torch.where((cs > anc_sc)[:, None, None], cem, init_tr)
                    names.append(f"branch{b_rank}_{m_tag}_cem")
                    trajs.append(chosen[0].cpu().numpy().astype(np.float32))

        np.savez_compressed(
            branch_dir / f"{tok}.npz",
            names=np.array(names),
            trajectories=np.array(trajs, dtype=np.float32),
            branch_ids=np.array(branch_ids, dtype=np.int32),
            branch_tags=np.array(branch_tags),
            branch_init_orig_scores=np.array(branch_init_orig_scores, dtype=np.float32),
            branch_init_a_scores=np.array(branch_init_a_scores, dtype=np.float32),
            bank_orig_scores=bank_b.cpu().numpy().astype(np.float32),
            bank_method_scores=bank_a.cpu().numpy().astype(np.float32),
            bank_comfort=bank_comfort.cpu().numpy().astype(np.float32),
        )
        safe_reserve_vram(torch, target_frac=args.target_vram_frac)
        if (idx + 1) % 5 == 0 or idx + 1 == len(selected_entries):
            print(f"[ENTROPY_MINER GPU] {idx + 1}/{len(selected_entries)} ({tok})", flush=True)

    for h in (h_s, h_m, h_p):
        h.remove()


# ---------------------------------------------------------------------------
# Phase 2: Official NAVSIM PDMS Oracle on All Branched Rollouts
# ---------------------------------------------------------------------------


def _oracle_branch_one(task: Tuple[str, Dict[str, Any]]) -> str:
    out_str, entry = task
    import lzma
    import pickle
    import numpy as np

    from src.utils.paths import add_experiment_paths

    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate

    out_dir = Path(out_str)
    tok = entry["token"]
    bpath = out_dir / "branches" / f"{tok}.npz"
    if not bpath.exists():
        return tok
    cachepath = Path(entry["source_root"]) / "metric_cache" / entry["log"] / "unknown" / tok / "metric_cache.pkl"
    if not cachepath.exists():
        with np.load(entry["oracle"]) as z:
            cachepath = Path(str(z["metric_cache_path"]))
    with lzma.open(cachepath, "rb") as f:
        cache = pickle.load(f)
    with np.load(bpath) as z:
        tr = z["trajectories"]
        flat = np.round(tr.reshape(len(tr), -1), 5)
        _, uniq_idx, inv_idx = np.unique(flat, axis=0, return_index=True, return_inverse=True)
        res = evaluate(cache, tr[uniq_idx], check=True)
        expanded = {
            k: (v[inv_idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(uniq_idx) else v)
            for k, v in res.items()
        }
        np.savez_compressed(out_dir / "oracle" / f"{tok}.npz", names=z["names"], **expanded)
    return tok


def run_oracle(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    (args.output_dir / "oracle").mkdir(parents=True, exist_ok=True)
    scr = json.loads((args.output_dir / "entropy_screening.json").read_text())
    sel_toks = set(scr["selected_tokens"])
    entries = [
        r
        for r in json.loads((args.algo_a_run / "manifest.json").read_text())["scenes"]
        if r["split"] == args.split and r["token"] in sel_toks
    ]
    with ProcessPoolExecutor(max_workers=args.oracle_workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_oracle_branch_one, (str(args.output_dir), e)) for e in entries]
        for i, fut in enumerate(as_completed(jobs)):
            tok = fut.result()
            if (i + 1) % 10 == 0 or i + 1 == len(entries):
                print(f"[ENTROPY_MINER ORACLE] {i + 1}/{len(entries)} ({tok})", flush=True)


# ---------------------------------------------------------------------------
# Phase 3: Long-Term Horizon Scoring + Failure-Mode Dataset Export + W&B
# ---------------------------------------------------------------------------


def _compute_log_horizon_continuation_pdms(
    branch_traj: Any,
    single_pdms: float,
    single_valid: float,
    future_entries: List[Dict[str, Any]],
    gamma: float = 0.85,
) -> Tuple[float, float]:
    """Compute discounted multi-step log-horizon rollout PDMS across consecutive frames `t..t+H-1`.

    Projects the branch's terminal kinematic intent (speed & lateral offset trend) to
    select the kinematically most consistent continuation in each subsequent frame
    `t+h` of the same recording log and compounds validity multiplicatively.
    """
    import numpy as np

    if single_valid < 0.5:
        # Invalid maneuver at step t terminates rollout survival immediately!
        return float(single_pdms * 0.5), 0.0

    # Branch kinematic signature: mean forward displacement & lateral endpoint
    b_xy = np.asarray(branch_traj[:, :2], dtype=np.float64)
    b_fwd = float(b_xy[-1, 0])
    b_lat = float(b_xy[-1, 1])

    weighted_sum = single_pdms
    weight_total = 1.0
    survival = 1.0

    for h, f_entry in enumerate(future_entries, start=1):
        w = gamma**h
        with np.load(f_entry["bank"]) as fb, np.load(f_entry["oracle"]) as fo:
            keep = np.isfinite(fo["oracle"])
            f_tr = fb["trajectories"][keep]
            f_y = fo["oracle"][keep] * 100.0
            f_val = (fo["components"][keep, :4].prod(-1) == 1).astype(np.float64)
            # Match continuation trajectory with closest kinematic intent (longitudinal + lateral)
            f_fwd = f_tr[:, -1, 0]
            f_lat = f_tr[:, -1, 1]
            kin_dist = np.abs(f_fwd - b_fwd) / 10.0 + np.abs(f_lat - b_lat) / 2.0
            best_cont = int(np.argmin(kin_dist))
            cont_pdms = float(f_y[best_cont])
            cont_valid = float(f_val[best_cont])
            survival *= cont_valid
            weighted_sum += w * cont_pdms * survival
            weight_total += w

    return float(weighted_sum / weight_total), float(survival)


def run_build_dataset(args: argparse.Namespace) -> None:
    import numpy as np

    from src.cv_algorithms.cem_gap_metrics import (
        compute_cem_aligned_bank_metrics,
        compute_long_term_rollout_metrics,
    )
    from src.cv_algorithms.e2e_metrics import init_wandb_run

    scr = json.loads((args.output_dir / "entropy_screening.json").read_text())
    ent_by_tok = {r["token"]: r for r in scr["frames"]}
    sel_toks = set(scr["selected_tokens"])
    all_entries = [
        r for r in json.loads((args.algo_a_run / "manifest.json").read_text())["scenes"] if r["split"] == args.split
    ]
    by_log = _group_chronological_logs(all_entries)

    ds_dir = args.output_dir / "failure_mode_dataset"
    samp_dir = ds_dir / "samples"
    samp_dir.mkdir(parents=True, exist_ok=True)

    failure_records: List[Dict[str, Any]] = []
    long_term_eval_orig: List[Dict[str, float]] = []
    long_term_eval_method: List[Dict[str, float]] = []
    taxonomy_counts: Counter[str] = Counter()

    for log_name, log_rows in by_log.items():
        for pos, entry in enumerate(log_rows):
            tok = entry["token"]
            if tok not in sel_toks:
                continue
            bpath = args.output_dir / "branches" / f"{tok}.npz"
            opath = args.output_dir / "oracle" / f"{tok}.npz"
            if not bpath.exists() or not opath.exists():
                continue

            future_entries = log_rows[pos + 1 : pos + args.horizon_steps]

            with np.load(bpath) as bz, np.load(opath) as oz, np.load(entry["bank"]) as bank, np.load(entry["oracle"]) as borc:
                names = [str(x) for x in oz["names"]]
                name_to_idx = {nm: i for i, nm in enumerate(names)}
                k_branches = len(bz["branch_ids"])

                # Evaluate bank metrics (legacy + CEM-aligned)
                m_orig_bank = compute_cem_aligned_bank_metrics(
                    bz["bank_orig_scores"],
                    borc["oracle"],
                    borc["components"],
                    bank["sources"],
                    trajectories_np=bank["trajectories"],
                    comfort_costs_np=bz["bank_comfort"],
                )
                m_meth_bank = compute_cem_aligned_bank_metrics(
                    bz["bank_method_scores"],
                    borc["oracle"],
                    borc["components"],
                    bank["sources"],
                    trajectories_np=bank["trajectories"],
                    comfort_costs_np=bz["bank_comfort"],
                    clean_scores_np=bz["bank_orig_scores"],
                )

                b_orig_s = bz["branch_init_orig_scores"].astype(np.float64)
                b_meth_s = bz["branch_init_a_scores"].astype(np.float64)

                # Per-branch single-step AND long-term rollout PDMS
                b_single_orig, b_lt_orig, b_surv_orig = [], [], []
                b_single_meth, b_lt_meth, b_surv_meth = [], [], []
                for b in range(k_branches):
                    io = name_to_idx[f"branch{b}_orig_cem"]
                    im = name_to_idx[f"branch{b}_method_cem"]
                    sp_o = float(oz["oracle"][io] * 100.0)
                    sv_o = float(oz["components"][io, :4].prod() == 1)
                    lt_o, surv_o = _compute_log_horizon_continuation_pdms(
                        bz["trajectories"][io], sp_o, sv_o, future_entries, gamma=args.gamma
                    )
                    b_single_orig.append(sp_o)
                    b_lt_orig.append(lt_o)
                    b_surv_orig.append(surv_o)

                    sp_m = float(oz["oracle"][im] * 100.0)
                    sv_m = float(oz["components"][im, :4].prod() == 1)
                    lt_m, surv_m = _compute_log_horizon_continuation_pdms(
                        bz["trajectories"][im], sp_m, sv_m, future_entries, gamma=args.gamma
                    )
                    b_single_meth.append(sp_m)
                    b_lt_meth.append(lt_m)
                    b_surv_meth.append(surv_m)

                lt_metrics_o = compute_long_term_rollout_metrics(
                    b_orig_s, np.array(b_lt_orig), np.array(b_surv_orig)
                )
                lt_metrics_m = compute_long_term_rollout_metrics(
                    b_meth_s, np.array(b_lt_meth), np.array(b_surv_meth)
                )
                long_term_eval_orig.append(lt_metrics_o)
                long_term_eval_method.append(lt_metrics_m)

                # Detect inversions!
                # 1) Branch-level inversion under method: best-ranked branch loses to lower-ranked branch
                top_b_meth = int(np.argmax(b_meth_s))
                best_lt_b = int(np.argmax(b_lt_meth))
                branch_lt_regret = float(b_lt_meth[best_lt_b] - b_lt_meth[top_b_meth])
                branch_single_regret = float(max(b_single_meth) - b_single_meth[top_b_meth])

                # 2) Method-level inversion: bank ranking improved yet E2E rollout degraded!
                top_b_orig = int(np.argmax(b_orig_s))
                delta_bank_qual = float(
                    (m_meth_bank.get("quality_ooc_acc", float("nan")) - m_orig_bank.get("quality_ooc_acc", float("nan")))
                    * 100.0
                )
                delta_e2e_single = float(b_single_meth[top_b_meth] - b_single_orig[top_b_orig])
                delta_e2e_lt = float(b_lt_meth[top_b_meth] - b_lt_orig[top_b_orig])

                is_method_inversion = (
                    math.isfinite(delta_bank_qual) and delta_bank_qual > 0.0 and delta_e2e_single <= -args.min_inversion_gap
                )
                is_branch_inversion = branch_lt_regret >= args.min_inversion_gap

                if is_method_inversion or is_branch_inversion:
                    # Root-cause failure taxonomy classification
                    d_elite_inv = m_meth_bank.get("elite_top8_invalid_rate", 0.0) - m_orig_bank.get(
                        "elite_top8_invalid_rate", 0.0
                    )
                    d_centroid = m_meth_bank.get("elite_centroid_collapse_gap", 0.0) - m_orig_bank.get(
                        "elite_centroid_collapse_gap", 0.0
                    )
                    d_comfort = m_meth_bank.get("comfort_adj_top1_pdms", 0.0) - m_orig_bank.get(
                        "comfort_adj_top1_pdms", 0.0
                    )

                    if b_surv_meth[top_b_meth] < 0.5 and d_elite_inv > 0.05:
                        category = "invalid_tail_leakage"
                    elif d_centroid > 5.0:
                        category = "multimodal_centroid_collapse"
                    elif branch_lt_regret > branch_single_regret + 3.0:
                        category = "long_term_horizon_myopia"
                    elif d_comfort <= -2.0:
                        category = "comfort_scale_flip"
                    elif top_b_meth != top_b_orig:
                        category = "anchor_misdirection"
                    else:
                        category = "goodhart_cem_drift"

                    taxonomy_counts[category] += 1
                    sample_npz = samp_dir / f"{tok}_branches.npz"
                    np.savez_compressed(
                        sample_npz,
                        names=oz["names"],
                        trajectories=bz["trajectories"],
                        oracle_pdms=oz["oracle"],
                        oracle_components=oz["components"],
                        branch_init_orig_scores=b_orig_s,
                        branch_init_method_scores=b_meth_s,
                        branch_single_orig=np.array(b_single_orig),
                        branch_single_method=np.array(b_single_meth),
                        branch_long_term_orig=np.array(b_lt_orig),
                        branch_long_term_method=np.array(b_lt_meth),
                    )
                    failure_records.append(
                        {
                            "token": tok,
                            "log": log_name,
                            "session": entry["session"],
                            "images": entry["images"],
                            "sample_npz": str(sample_npz),
                            "composite_entropy": ent_by_tok[tok]["composite_entropy"],
                            "spatial_dispersion_m": ent_by_tok[tok]["spatial_dispersion_m"],
                            "disagreement_jsd": ent_by_tok[tok]["disagreement_jsd"],
                            "inversion_type": (
                                "both"
                                if (is_method_inversion and is_branch_inversion)
                                else ("method_ranking_up_e2e_down" if is_method_inversion else "branch_ranking_inversion")
                            ),
                            "failure_category": category,
                            "bank_delta_quality_pp": delta_bank_qual,
                            "e2e_single_delta_pdms": delta_e2e_single,
                            "e2e_long_term_delta_pdms": delta_e2e_lt,
                            "branch_single_regret": branch_single_regret,
                            "branch_long_term_regret": branch_lt_regret,
                            "elite8_invalid_delta": float(d_elite_inv),
                            "centroid_collapse_delta": float(d_centroid),
                            "n_future_horizon_frames": len(future_entries),
                        }
                    )

    # Save Failure-Mode Dataset manifest.jsonl + taxonomy + long-term summary
    with (ds_dir / "manifest.jsonl").open("w") as mf:
        for rec in failure_records:
            mf.write(json.dumps(rec, allow_nan=True) + "\n")

    def _agg(rows_m: List[Dict[str, float]]) -> Dict[str, float]:
        if not rows_m:
            return {}
        keys = sorted({k for r in rows_m for k in r})
        return {k: float(np.nanmean([r[k] for r in rows_m if k in r])) for k in keys}

    lt_summary = {
        "n_branched_high_entropy_frames": len(long_term_eval_orig),
        "n_mined_failure_cases": len(failure_records),
        "taxonomy_counts": dict(taxonomy_counts),
        "orig_long_term": _agg(long_term_eval_orig),
        "method_long_term": _agg(long_term_eval_method),
    }
    dump_json(ds_dir / "failure_taxonomy.json", lt_summary)

    # Markdown summary report
    o_lt, m_lt = lt_summary["orig_long_term"], lt_summary["method_long_term"]
    md = [
        f"# Entropy-Guided Branching Rollout & Failure-Mode Dataset ({args.split})",
        "",
        f"- High-entropy branched frames: **{len(long_term_eval_orig)}** (top {args.entropy_top_pct*100:.0f}%, max {args.max_branches_per_log}/log, K={args.branch_k} diverse branches, horizon H={args.horizon_steps})",
        f"- Mined Ranking-vs-E2E inversion cases saved to dataset: **{len(failure_records)}** (`{ds_dir / 'manifest.jsonl'}`)",
        "",
        "## 1. Long-Term Log-Horizon Metrics (High-Entropy Branched Frames)",
        "",
        "| Metric | Original | Algorithm A | Δ |",
        "|---|---:|---:|---:|",
    ]
    for k, label, scale in [
        ("long_term_pairwise_ranking", "Long-Term Pairwise Ranking % ↑", 100.0),
        ("long_term_top1_regret", "Long-Term Top-1 Regret (PDMS) ↓", 1.0),
        ("long_term_selected_pdms", "Long-Term Selected PDMS ↑", 1.0),
        ("long_term_survival_rate", "Long-Term Horizon Survival % ↑", 100.0),
        ("branch_inversion_rate", "Branch Ranking Inversion Rate % ↓", 100.0),
    ]:
        ov = o_lt.get(k, float("nan")) * scale
        mv = m_lt.get(k, float("nan")) * scale
        md.append(f"| {label} | {ov:.2f} | {mv:.2f} | {mv - ov:+.2f} |")

    md += ["", "## 2. Mined Failure-Mode Taxonomy", "", "| Failure Category | Count | Share |", "|---|---:|---:|"]
    tot_f = max(1, len(failure_records))
    for cat, cnt in taxonomy_counts.most_common():
        md.append(f"| `{cat}` | {cnt} | {cnt / tot_f * 100:.1f}% |")

    (args.output_dir / "FAILURE_MODES_REPORT.md").write_text("\n".join(md) + "\n")
    print(f"[ENTROPY_MINER] Exported {len(failure_records)} failure cases to {ds_dir}", flush=True)

    if args.wandb_project:
        run = init_wandb_run(
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run_name or f"entropy_failure_miner_{args.split}",
            group=args.wandb_group or "cem_gap_diagnosis",
            tags=["failure_mode_mining", "entropy_branching", "long_term_metrics", args.split],
            config=scr,
        )
        if run is not None:
            import wandb

            wandb.log(
                {
                    "failure_miner/n_branched_frames": len(long_term_eval_orig),
                    "failure_miner/n_mined_failures": len(failure_records),
                    **{f"long_term/orig/{k}": v for k, v in o_lt.items()},
                    **{f"long_term/method/{k}": v for k, v in m_lt.items()},
                    **{f"taxonomy/{k}": v for k, v in taxonomy_counts.items()},
                }
            )
            if failure_records:
                fcols = [
                    "token", "log", "inversion_type", "failure_category", "composite_entropy",
                    "bank_delta_quality_pp", "e2e_single_delta_pdms", "e2e_long_term_delta_pdms",
                    "branch_long_term_regret", "elite8_invalid_delta", "centroid_collapse_delta",
                ]
                wandb.log(
                    {
                        "mined_failure_cases": wandb.Table(
                            columns=fcols, data=[[r[c] for c in fcols] for r in failure_records[:200]]
                        )
                    }
                )
            if args.upload_wandb_artifact and failure_records:
                art = wandb.Artifact(
                    name=f"cv-ad-cem-failure-modes-{args.split}",
                    type="dataset",
                    description="Entropy-guided branching rollout dataset of Ranking-vs-E2E inversion failures.",
                    metadata=lt_summary,
                )
                art.add_dir(str(ds_dir))
                run.log_artifact(art)
            run.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--phase", choices=("all", "mine_gpu", "oracle", "build_dataset"), default="all")
    p.add_argument("--algo-a-run", type=Path, default=ROOT / "runs/algorithm_a_20261225")
    p.add_argument("--candidate-file", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--entropy-top-pct", type=float, default=0.25, help="Fraction of highest-entropy frames to branch")
    p.add_argument("--max-branches-per-log", type=int, default=5, help="Cap branch points per recording log")
    p.add_argument("--branch-k", type=int, default=4, help="Number of diverse top-K trajectories per branch frame")
    p.add_argument("--horizon-steps", type=int, default=3, help="Number of chronological log frames for long-term PDMS")
    p.add_argument("--gamma", type=float, default=0.85, help="Long-term horizon discount factor")
    p.add_argument("--min-inversion-gap", type=float, default=2.0, help="Min PDMS drop (x100) to flag inversion")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--oracle-workers", type=int, default=4)
    p.add_argument("--target-vram-frac", type=float, default=0.0)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default=None)
    p.add_argument("--upload-wandb-artifact", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.phase == "mine_gpu":
        run_mine_gpu(args)
        return
    if args.phase == "oracle":
        run_oracle(args)
        return
    if args.phase == "build_dataset":
        run_build_dataset(args)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--split", args.split,
        "--algo-a-run", str(args.algo_a_run),
        "--output-dir", str(args.output_dir),
        "--entropy-top-pct", str(args.entropy_top_pct),
        "--max-branches-per-log", str(args.max_branches_per_log),
        "--branch-k", str(args.branch_k),
        "--horizon-steps", str(args.horizon_steps),
        "--gamma", str(args.gamma),
        "--min-inversion-gap", str(args.min_inversion_gap),
        "--seed", str(args.seed),
        "--max-scenes", str(args.max_scenes),
        "--oracle-workers", str(args.oracle_workers),
        "--target-vram-frac", str(args.target_vram_frac),
    ]
    if args.candidate_file:
        base_cmd += ["--candidate-file", str(args.candidate_file)]
    if args.wandb_project:
        base_cmd += ["--wandb-project", args.wandb_project]
    if args.wandb_entity:
        base_cmd += ["--wandb-entity", args.wandb_entity]
    if args.wandb_run_name:
        base_cmd += ["--wandb-run-name", args.wandb_run_name]
    if args.wandb_group:
        base_cmd += ["--wandb-group", args.wandb_group]
    if args.upload_wandb_artifact:
        base_cmd += ["--upload-wandb-artifact"]

    for ph in ("mine_gpu", "oracle", "build_dataset"):
        subprocess.run([*base_cmd, "--phase", ph], check=True, timeout=7200)


if __name__ == "__main__":
    main()
