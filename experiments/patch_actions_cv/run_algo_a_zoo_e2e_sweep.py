"""Sharded parallel GPU E2E CEM benchmark for the full Algorithm A Zoo + Alpha Sweep.

Directly answers two core scientific questions:
  1. Does optimizing legacy ranking-quality metrics (pairwise quality, native
     accuracy, top-1 regret) improve End-to-End CEM performance, or does it
     trigger a Goodhart inversion as blend strength `alpha` increases?
  2. Across 25-40 `(Algorithm A, alpha)` candidates, which proxy metrics
     (legacy bank vs. CEM-aligned vs. long-term) actually rank models in the
     same order as true E2E CEM PDMS and achieve zero Model-Selection Regret?

Key engineering features for H100 speed & full traceback:
  - Single backbone + native-proposal forward pass per scene shared across ALL
    candidate Algorithm A models (up to 15x faster than separate runs!).
  - Native scene sharding (`--shard-id i --num-shards N`) so 2-4 GPU workers
    run simultaneously on an H100 while respecting any pre-existing GPU job.
  - Full per-candidate & per-scene traceback saved to JSON/NPZ + logged to W&B
    (Leaderboard Table, Alpha-Sweep Goodhart Curves, Cross-Model Metric Alignment
    & Selection-Regret Table).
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
from typing import Any, Dict, List, Tuple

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


def safe_reserve_vram(torch_mod: Any, target_frac: float = 0.92, min_free_gib: float = 3.0) -> None:
    """Safely top up global GPU occupancy up to `target_frac` without hurting existing jobs."""
    if target_frac <= 0.0 or not torch_mod.cuda.is_available():
        return
    blocks = []
    try:
        while True:
            free_b, total_b = torch_mod.cuda.mem_get_info()
            used_frac = 1.0 - free_b / total_b
            if used_frac >= target_frac or free_b < min_free_gib * (1024**3):
                break
            blocks.append(torch_mod.empty(128 * 1024**2, dtype=torch_mod.uint8, device="cuda"))
    except RuntimeError:
        pass
    finally:
        del blocks


def load_entries(algo_a_run: Path, split: str, max_scenes: int = 0) -> List[Dict[str, Any]]:
    rows = [r for r in json.loads((algo_a_run / "manifest.json").read_text())["scenes"] if r["split"] == split]
    if max_scenes > 0:
        rows = rows[:max_scenes]
    return rows


def load_zoo_candidates(zoo_manifest: Path, filter_families: List[str] | None = None) -> List[Dict[str, Any]]:
    data = json.loads(zoo_manifest.read_text())
    cands = data["candidates"] if isinstance(data, dict) and "candidates" in data else data
    if filter_families:
        fset = set(filter_families)
        cands = [c for c in cands if c.get("family", c["name"]) in fset or c["name"] in fset]
    return cands


# ---------------------------------------------------------------------------
# Phase 1: Sharded GPU Predict (Shared Backbone + All Zoo Candidates)
# ---------------------------------------------------------------------------


def run_predict(args: argparse.Namespace) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    from algorithm_a_runtime import Adapter
    from src.cv_algorithms.trajectory_reranker import numeric_features
    from src.utils.paths import add_experiment_paths

    add_experiment_paths(ROOT)
    from build_bank import corridor_weights, dcs, load_model, pooled_features
    from navsim.agents.utils import cem_utils as cu

    torch.set_num_threads(4)
    safe_reserve_vram(torch, target_frac=args.target_vram_frac)

    candidates = load_zoo_candidates(args.zoo_manifest, args.families)
    all_entries = load_entries(args.algo_a_run, args.split, args.max_scenes)
    shard_entries = [e for i, e in enumerate(all_entries) if i % args.num_shards == args.shard_id]

    adapters = {c["name"]: Adapter(c, device="cuda") for c in candidates}
    method_names = ["original"] + [c["name"] for c in candidates]

    # Deduplicate shared underlying models (multiple alphas of the same model reuse predictions!)
    unique_model_keys: Dict[str, str] = {}
    for c in candidates:
        mkey = json.dumps(
            {
                "kind": c.get("kind", "neural"),
                "model_path": c.get("model_path"),
                "safety_model_path": c.get("safety_model_path"),
                "checkpoint_path": c.get("checkpoint_path"),
                "name_if_neural": c.get("family") if c.get("kind", "neural") in ("neural", "ensemble") else None,
            },
            sort_keys=True,
        )
        unique_model_keys[c["name"]] = mkey

    # Map each unique model key to one representative adapter for raw `.predict()`
    rep_adapter: Dict[str, Adapter] = {}
    for c in candidates:
        mk = unique_model_keys[c["name"]]
        if mk not in rep_adapter:
            rep_adapter[mk] = adapters[c["name"]]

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

    pred_dir = args.output_dir / "predictions"
    bank_dir = args.output_dir / "bank_scores"
    pred_dir.mkdir(parents=True, exist_ok=True)
    bank_dir.mkdir(parents=True, exist_ok=True)

    if args.shard_id == 0:
        dump_json(
            args.output_dir / "protocol.json",
            {
                "split": args.split,
                "n_scenes": len(all_entries),
                "n_sessions": len({r["session"] for r in all_entries}),
                "seeds": list(args.seeds),
                "methods": method_names,
                "candidates": candidates,
                "num_shards": args.num_shards,
            },
        )

    timing_path = args.output_dir / f"timings_shard{args.shard_id}.jsonl"
    with timing_path.open("w", buffering=1) as tlog:
        for idx, entry in enumerate(shard_entries):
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
                # 1. Shared single backbone & native generation forward pass
                t_bb0 = time.perf_counter()
                nat_out = model({"image": image, "ego_status": ego})
                native = nat_out["proposals"]
                memory = capture["memory"]
                patches = capture["patches"]
                global_feat = patches.flatten(0, 1).float().mean(0)
                ego_token = model.hist_encoding(ego[:, -1])[:, None]
                speed, pa, pw = dcs._boundary_from_ego_status(ego, 0.5)
                torch.cuda.synchronize()
                backbone_ms = (time.perf_counter() - t_bb0) * 1000.0

                # Helper: compute DrivoR base + features once for any trajectory batch
                def featurize(tr: torch.Tensor):
                    base = model._score_trajectories(tr, memory, ego_token)[0]
                    logits = torch.stack([capture[k][0] for k in SCORE_KEYS], -1)
                    num = numeric_features(tr[0], ego[0, -1], base, logits)
                    w = corridor_weights(tr[0], bank["ks"], bank["rts"])
                    _, loc, _ = pooled_features(patches, w)
                    return base, num, loc

                # 2. Fixed-bank scores for ALL zoo candidates (reusing shared base + features!)
                bank_tr = torch.from_numpy(bank["trajectories"]).float()[None].cuda()
                bank_base, bank_num, bank_loc = featurize(bank_tr)
                bank_comfort = cu.comfort_cost_from_traj(bank_tr, speed, pa, pw, 0.5)[0]
                is_nat_bank = torch.from_numpy(bank["sources"] == "native").cuda()
                raw_bank_preds = {
                    mk: ad.predict(bank_num, global_feat, bank_loc) for mk, ad in rep_adapter.items()
                }
                bank_scores_dict = {"original": bank_base.cpu().numpy().astype(np.float32)}
                for c in candidates:
                    ad = adapters[c["name"]]
                    rp = raw_bank_preds[unique_model_keys[c["name"]]]
                    bl = ad.blend(bank_base, rp, bank_base[is_nat_bank], rp[is_nat_bank])
                    bank_scores_dict[c["name"]] = bl.cpu().numpy().astype(np.float32)

                np.savez_compressed(
                    bank_dir / f"{tok}.npz",
                    comfort_cost=bank_comfort.cpu().numpy().astype(np.float32),
                    **{f"s_{i}": bank_scores_dict[m] for i, m in enumerate(method_names)},
                )

                # 3. Native proposals features & raw predictions once
                nat_base, nat_num, nat_loc = featurize(native)
                raw_nat_preds = {
                    mk: ad.predict(nat_num, global_feat, nat_loc) for mk, ad in rep_adapter.items()
                }

                # 4. Run paired E2E CEM across all methods x seeds
                names: List[str] = []
                trajs: List[np.ndarray] = []

                for method in method_names:
                    ad = adapters.get(method)
                    if ad is None:
                        nat_scores = nat_base
                    else:
                        nat_p = raw_nat_preds[unique_model_keys[method]]
                        nat_scores = ad.blend(nat_base, nat_p, nat_base, nat_p)
                    anchor = native[0, int(nat_scores.argmax())][None]

                    def make_score_fn(cur_ad: Any, cur_nat_p: Any):
                        if cur_ad is None:
                            return lambda tr: model._score_trajectories(tr, memory, ego_token)

                        def _fn(tr: torch.Tensor) -> torch.Tensor:
                            b = model._score_trajectories(tr, memory, ego_token)[0]
                            lg = torch.stack([capture[k][0] for k in SCORE_KEYS], -1)
                            nm = numeric_features(tr[0], ego[0, -1], b, lg)
                            if cur_ad.needs_local:
                                ww = corridor_weights(tr[0], bank["ks"], bank["rts"])
                                _, lc, _ = pooled_features(patches, ww)
                            else:
                                lc = torch.zeros((len(b), 384), device="cuda")
                            pr = cur_ad.predict(nm, global_feat, lc)
                            return cur_ad.blend(b, pr, nat_base, cur_nat_p)[None]

                        return _fn

                    score_fn = make_score_fn(ad, None if ad is None else raw_nat_preds[unique_model_keys[method]])
                    anc_score = (
                        score_fn(anchor[:, None]).squeeze(1)
                        - 0.05 * cu.comfort_cost_from_traj(anchor[:, None], speed, pa, pw, 0.5).squeeze(1)
                    )

                    for seed in args.seeds:
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        cem, cs, _ = cu.cem_optimize(
                            score_fn,
                            native,
                            speed,
                            pa,
                            pw,
                            init_traj=anchor,
                            num_iterations=5,
                            num_samples=64,
                            num_elites=8,
                            dt=0.5,
                            comfort_weight=0.05,
                            anchor_weight=0.5,
                        )
                        use_cem = cs > anc_score
                        chosen = torch.where(use_cem[:, None, None], cem, anchor)
                        tr_np = chosen[0].cpu().numpy().astype(np.float32)
                        torch.cuda.synchronize()
                        search_ms = (time.perf_counter() - t0) * 1000.0
                        names.append(f"{method}_seed{seed}")
                        trajs.append(tr_np)
                        tlog.write(
                            json.dumps(
                                {
                                    "token": tok,
                                    "method": method,
                                    "seed": seed,
                                    "backbone_ms": backbone_ms,
                                    "search_ms": search_ms,
                                    "total_ms": backbone_ms + search_ms,
                                    "use_cem": bool(use_cem.item()),
                                }
                            )
                            + "\n"
                        )

            out_npz = pred_dir / f"{tok}.npz"
            tmp_npz = out_npz.with_suffix(".partial")
            with tmp_npz.open("wb") as f:
                np.savez_compressed(f, names=np.array(names), trajectories=np.array(trajs))
            tmp_npz.replace(out_npz)
            safe_reserve_vram(torch, target_frac=args.target_vram_frac)
            if (idx + 1) % 5 == 0 or idx + 1 == len(shard_entries):
                print(
                    f"[ZOO_PREDICT shard {args.shard_id}/{args.num_shards}] {idx + 1}/{len(shard_entries)} ({tok})",
                    flush=True,
                )

    for h in (h_s, h_m, h_p):
        h.remove()


# ---------------------------------------------------------------------------
# Phase 2: Deduplicated Official NAVSIM PDMS Oracle
# ---------------------------------------------------------------------------


def _oracle_one(task: Tuple[str, Dict[str, Any]]) -> str:
    out_str, entry = task
    import lzma
    import pickle
    import numpy as np

    from src.utils.paths import add_experiment_paths

    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate

    out_dir = Path(out_str)
    tok = entry["token"]
    target = out_dir / "oracle" / f"{tok}.npz"
    if target.exists():
        return tok
    cachepath = Path(entry["source_root"]) / "metric_cache" / entry["log"] / "unknown" / tok / "metric_cache.pkl"
    if not cachepath.exists():
        with np.load(entry["oracle"]) as z:
            cachepath = Path(str(z["metric_cache_path"]))
    with lzma.open(cachepath, "rb") as f:
        cache = pickle.load(f)
    with np.load(out_dir / "predictions" / f"{tok}.npz") as z:
        tr = z["trajectories"]
        flat = np.round(tr.reshape(len(tr), -1), 5)
        _, uniq_idx, inv_idx = np.unique(flat, axis=0, return_index=True, return_inverse=True)
        res = evaluate(cache, tr[uniq_idx], check=True)
        expanded = {
            k: (v[inv_idx] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(uniq_idx) else v)
            for k, v in res.items()
        }
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as f:
            np.savez_compressed(f, names=z["names"], **expanded)
        tmp.replace(target)
    return tok


def run_oracle(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    (args.output_dir / "oracle").mkdir(parents=True, exist_ok=True)
    entries = load_entries(args.algo_a_run, args.split, args.max_scenes)
    with ProcessPoolExecutor(max_workers=args.oracle_workers, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_oracle_one, (str(args.output_dir), e)) for e in entries]
        for i, fut in enumerate(as_completed(jobs)):
            tok = fut.result()
            if (i + 1) % 10 == 0 or i + 1 == len(entries):
                print(f"[ZOO_ORACLE] {i + 1}/{len(entries)} ({tok})", flush=True)


# ---------------------------------------------------------------------------
# Phase 3: Goodhart Curve + Cross-Model Metric Alignment & W&B Leaderboard
# ---------------------------------------------------------------------------


def run_analyze(args: argparse.Namespace) -> None:
    import numpy as np

    from src.cv_algorithms.cem_gap_metrics import (
        compute_cem_aligned_bank_metrics,
        evaluate_cross_model_metric_alignment,
    )
    from src.cv_algorithms.e2e_metrics import init_wandb_run

    protocol = json.loads((args.output_dir / "protocol.json").read_text())
    methods: List[str] = protocol["methods"]
    cand_meta = {c["name"]: c for c in protocol["candidates"]}
    entries = load_entries(args.algo_a_run, args.split, args.max_scenes)

    # Load all timings across shards
    timing_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    use_cem_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    for tf in sorted(args.output_dir.glob("timings_shard*.jsonl")):
        for line in tf.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["method"] in timing_by_method:
                timing_by_method[r["method"]].append(float(r["total_ms"]))
                use_cem_by_method[r["method"]].append(float(r["use_cem"]))

    # Aggregate E2E + Bank metrics for EVERY candidate
    e2e_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    bank_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for entry in entries:
        tok = entry["token"]
        with (
            np.load(args.output_dir / "oracle" / f"{tok}.npz") as ez,
            np.load(args.output_dir / "bank_scores" / f"{tok}.npz") as bz,
            np.load(entry["bank"]) as bank,
            np.load(entry["oracle"]) as borc,
        ):
            enames = [str(x) for x in ez["names"]]
            comfort = bz["comfort_cost"]
            clean_s = bz["s_0"]
            nat_dist = bank["native_distance"] if "native_distance" in bank else None

            for m_idx, m in enumerate(methods):
                ii = [i for i, nm in enumerate(enames) if nm.rsplit("_seed", 1)[0] == m]
                sc = ez["oracle"][ii]
                cp = ez["components"][ii]
                e2e_rows[m].append(
                    {
                        "token": tok,
                        "session": entry["session"],
                        "pdms": float(sc.mean() * 100.0),
                        "invalid": float((cp[:, :4].prod(-1) == 0).mean()),
                        "collision": float((cp[:, 0] < 1.0).mean()),
                        "dac": float((cp[:, 1] < 1.0).mean()),
                        "progress": float(cp[:, 4].mean()),
                        "comfort": float(cp[:, 7].mean()),
                    }
                )
                bm = compute_cem_aligned_bank_metrics(
                    scores_np=bz[f"s_{m_idx}"],
                    oracle_np=borc["oracle"],
                    comp_np=borc["components"],
                    sources=bank["sources"],
                    trajectories_np=bank["trajectories"],
                    native_distance_np=nat_dist,
                    comfort_costs_np=comfort,
                    clean_scores_np=clean_s if m_idx > 0 else None,
                )
                bank_rows[m].append(bm)

    base_e2e = {r["token"]: r for r in e2e_rows["original"]}
    model_records: List[Dict[str, Any]] = []

    for m in methods:
        er = e2e_rows[m]
        br = bank_rows[m]
        d_pdms = [r["pdms"] - base_e2e[r["token"]]["pdms"] for r in er]
        d_inv = [r["invalid"] - base_e2e[r["token"]]["invalid"] for r in er]

        # Session bootstrap CI95
        sess = [r["session"] for r in er]
        groups = sorted(set(sess))
        if len(groups) >= 2:
            d_arr = np.asarray(d_pdms)
            s_arr = np.asarray(sess)
            gs = np.array([d_arr[s_arr == g].sum() for g in groups])
            gn = np.array([(s_arr == g).sum() for g in groups])
            draw = np.random.default_rng(20261226).integers(len(groups), size=(4000, len(groups)))
            ci95 = np.percentile(gs[draw].sum(1) / gn[draw].sum(1), [2.5, 97.5]).tolist()
        else:
            ci95 = [float(np.mean(d_pdms)), float(np.mean(d_pdms))]

        all_bkeys = sorted({k for r in br for k in r})
        proxy_means = {k: float(np.nanmean([r[k] for r in br if k in r])) for k in all_bkeys}
        meta_c = cand_meta.get(m, {})

        model_records.append(
            {
                "name": m,
                "family": meta_c.get("family", "baseline" if m == "original" else m),
                "kind": meta_c.get("kind", "baseline" if m == "original" else "unknown"),
                "alpha": float(meta_c.get("alpha", 0.0)),
                "e2e_pdms": float(np.mean([r["pdms"] for r in er])),
                "e2e_delta_pdms": float(np.mean(d_pdms)),
                "e2e_ci95": ci95,
                "e2e_invalid_pct": float(np.mean([r["invalid"] for r in er]) * 100.0),
                "e2e_delta_invalid_pp": float(np.mean(d_inv) * 100.0),
                "e2e_collision_pct": float(np.mean([r["collision"] for r in er]) * 100.0),
                "e2e_dac_pct": float(np.mean([r["dac"] for r in er]) * 100.0),
                "use_cem_rate": float(np.mean(use_cem_by_method[m])) if use_cem_by_method[m] else float("nan"),
                "median_ms": float(np.median(timing_by_method[m])) if timing_by_method[m] else float("nan"),
                "proxy_metrics": proxy_means,
            }
        )

    # Cross-Model Metric Alignment & Selection-Regret Test!
    metric_alignment = evaluate_cross_model_metric_alignment(model_records)
    sorted_models = sorted(model_records, key=lambda r: (-r["e2e_pdms"], r["e2e_invalid_pct"]))

    # Save full traceback
    summary = {
        "protocol": protocol,
        "leaderboard": sorted_models,
        "cross_model_metric_alignment": metric_alignment,
        "per_scene_e2e": e2e_rows,
    }
    dump_json(args.output_dir / "zoo_e2e_summary.json", summary)

    # Markdown report
    md: List[str] = [
        f"# Algorithm A Zoo × Alpha-Sweep E2E CEM Benchmark ({args.split})",
        "",
        f"Evaluated **{len(methods)}** candidates across **{len(entries)}** scenes × `{protocol['seeds']}` CEM seeds.",
        "",
        "## 1. Full Algorithm A E2E Leaderboard (with In-Bank & CEM-Aligned Traceback)",
        "",
        "| Model | Family | α | E2E PDMS ↑ | Δ E2E | E2E Inv% ↓ | Bank Qual% | Bank Top1 | Elite8 PDMS | Elite8 Inv% | Centroid Collapse |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted_models:
        pm = r["proxy_metrics"]
        md.append(
            f"| `{r['name']}` | {r['family']} | {r['alpha']:.2f} | **{r['e2e_pdms']:.3f}** "
            f"| {r['e2e_delta_pdms']:+.3f} | {r['e2e_invalid_pct']:.2f}% "
            f"| {pm.get('quality_ooc_acc', float('nan'))*100:.2f}% "
            f"| {pm.get('selected_oracle_pdms', float('nan')):.2f} "
            f"| {pm.get('elite_top8_mean_pdms', float('nan')):.2f} "
            f"| {pm.get('elite_top8_invalid_rate', float('nan'))*100:.2f}% "
            f"| {pm.get('elite_centroid_collapse_gap', float('nan')):+.2f} |"
        )

    md += [
        "",
        "## 2. Cross-Model Metric Alignment & Model-Selection Regret (Which Metric Picks the Best E2E Model?)",
        "",
        "| Proxy Metric | Family | Cross-Model ρ (E2E PDMS) | ρ (Safety) | Picked Model | Selection Regret (E2E PDMS) ↓ | Top-3 Overlap | Goodhart Trap? |",
        "|---|---|---:|---:|---|---:|---:|---|",
    ]
    for m in metric_alignment:
        md.append(
            f"| `{m['metric']}` | {m['family']} | {m['cross_model_spearman']:+.3f} "
            f"| {m['cross_model_safety_spearman']:+.3f} | `{m['selected_model']}` "
            f"| **{m['selection_regret_e2e_pdms']:.3f}** | {m['top3_overlap']*100:.0f}% "
            f"| {'⚠️ YES' if m['goodhart_inversion'] else 'no'} |"
        )

    report_path = args.output_dir / "ZOO_E2E_REPORT.md"
    report_path.write_text("\n".join(md) + "\n")
    print(f"[ZOO_ANALYZE] Wrote {report_path}", flush=True)

    if args.wandb_project:
        run = init_wandb_run(
            project=args.wandb_project,
            entity=args.wandb_entity,
            run_name=args.wandb_run_name or f"algo_a_zoo_sweep_{args.split}",
            group=args.wandb_group or "cem_gap_diagnosis",
            tags=["algo_a_zoo", "goodhart_sweep", "metric_alignment", args.split],
            config={"split": args.split, "n_models": len(methods), "n_scenes": len(entries)},
        )
        if run is not None:
            import wandb

            lb_cols = [
                "name", "family", "kind", "alpha", "e2e_pdms", "e2e_delta_pdms", "e2e_invalid_pct",
                "e2e_delta_invalid_pp", "quality_ooc_acc", "native_acc", "selected_oracle_pdms",
                "top1_regret_pdms", "elite_top8_mean_pdms", "elite_top8_invalid_rate",
                "elite_top8_cvar25_pdms", "local_anchor_basin_acc", "comfort_adj_top1_pdms",
                "elite_centroid_collapse_gap", "safety_penalized_elite8_utility", "median_ms",
            ]
            lb_rows = []
            for r in sorted_models:
                pm = r["proxy_metrics"]
                lb_rows.append(
                    [
                        r["name"], r["family"], r["kind"], r["alpha"], r["e2e_pdms"], r["e2e_delta_pdms"],
                        r["e2e_invalid_pct"], r["e2e_delta_invalid_pp"],
                        pm.get("quality_ooc_acc", float("nan")), pm.get("native_acc", float("nan")),
                        pm.get("selected_oracle_pdms", float("nan")), pm.get("top1_regret_pdms", float("nan")),
                        pm.get("elite_top8_mean_pdms", float("nan")), pm.get("elite_top8_invalid_rate", float("nan")),
                        pm.get("elite_top8_cvar25_pdms", float("nan")), pm.get("local_anchor_basin_acc", float("nan")),
                        pm.get("comfort_adj_top1_pdms", float("nan")), pm.get("elite_centroid_collapse_gap", float("nan")),
                        pm.get("safety_penalized_elite8_utility", float("nan")), r["median_ms"],
                    ]
                )
            wandb.log({"zoo_e2e_leaderboard": wandb.Table(columns=lb_cols, data=lb_rows)})

            if metric_alignment:
                ma_cols = list(metric_alignment[0].keys())
                wandb.log(
                    {
                        "cross_model_metric_alignment": wandb.Table(
                            columns=ma_cols, data=[[m[c] for c in ma_cols] for m in metric_alignment]
                        )
                    }
                )

            # Log alpha-sweep Goodhart curves per family
            families_present = sorted({r["family"] for r in model_records if r["family"] != "baseline"})
            for fam in families_present:
                pts = sorted([r for r in model_records if r["family"] == fam], key=lambda x: x["alpha"])
                if len(pts) >= 2:
                    for pt in pts:
                        pm = pt["proxy_metrics"]
                        wandb.log(
                            {
                                f"goodhart/{fam}/alpha": pt["alpha"],
                                f"goodhart/{fam}/e2e_pdms": pt["e2e_pdms"],
                                f"goodhart/{fam}/e2e_invalid_pct": pt["e2e_invalid_pct"],
                                f"goodhart/{fam}/bank_quality_ooc_pct": pm.get("quality_ooc_acc", float("nan")) * 100.0,
                                f"goodhart/{fam}/bank_top1_pdms": pm.get("selected_oracle_pdms", float("nan")),
                                f"goodhart/{fam}/elite8_invalid_pct": pm.get("elite_top8_invalid_rate", float("nan")) * 100.0,
                            }
                        )
            run.finish()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--phase", choices=("all", "predict", "oracle", "analyze"), default="all")
    p.add_argument("--algo-a-run", type=Path, default=ROOT / "runs/algorithm_a_20261225")
    p.add_argument("--zoo-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--families", type=str, nargs="*", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--max-scenes", type=int, default=0)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--oracle-workers", type=int, default=4)
    p.add_argument("--target-vram-frac", type=float, default=0.0)
    p.add_argument("--wandb-project", type=str, default=None)
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-run-name", type=str, default=None)
    p.add_argument("--wandb-group", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.phase == "predict":
        run_predict(args)
        return
    if args.phase == "oracle":
        run_oracle(args)
        return
    if args.phase == "analyze":
        run_analyze(args)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--split", args.split,
        "--algo-a-run", str(args.algo_a_run),
        "--zoo-manifest", str(args.zoo_manifest),
        "--output-dir", str(args.output_dir),
        "--max-scenes", str(args.max_scenes),
        "--oracle-workers", str(args.oracle_workers),
        "--target-vram-frac", str(args.target_vram_frac),
        "--seeds", *[str(s) for s in args.seeds],
    ]
    if args.families:
        base_cmd += ["--families", *args.families]
    if args.wandb_project:
        base_cmd += ["--wandb-project", args.wandb_project]
    if args.wandb_entity:
        base_cmd += ["--wandb-entity", args.wandb_entity]
    if args.wandb_run_name:
        base_cmd += ["--wandb-run-name", args.wandb_run_name]
    if args.wandb_group:
        base_cmd += ["--wandb-group", args.wandb_group]

    for ph in ("predict", "oracle", "analyze"):
        subprocess.run([*base_cmd, "--phase", ph], check=True, timeout=7200)


if __name__ == "__main__":
    main()
