"""Time-bounded, monitored AdaptiveISP experiments against a frozen DrivoR.

VRAM occupancy includes PyTorch's reusable allocator cache. Reserving that cache
does not imply that live tensors or GPU compute utilization reach the same rate.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=True))
    tmp.replace(path)


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=3600)
    parser.add_argument("--vram-target", type=float, default=0.92)
    parser.add_argument("--stages", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261225)
    return parser


class Monitor:
    def __init__(self, output, end):
        self.output, self.end = output, end
        self.stop = threading.Event()
        self.abort = threading.Event()
        self.last = {}
        self.samples, self.minimum, self.max_below = 0, 1.0, 0.0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        below_since = None
        with (self.output / "gpu_samples.jsonl").open("a", buffering=1) as out:
            while not self.stop.is_set():
                try:
                    result = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                         "--format=csv,noheader,nounits"],
                        capture_output=True, text=True, timeout=8, check=True,
                    )
                    # CUDA_VISIBLE_DEVICES exposes the allocated GPU; never touch other GPUs.
                    values = [float(x.strip()) for x in result.stdout.splitlines()[0].split(",")]
                    used, total, util, temp, power = values
                    fraction = used / total
                    now = time.monotonic()
                    below_since = (below_since or now) if fraction < 0.8 else None
                    below = now - below_since if below_since is not None else 0.0
                    self.max_below = max(self.max_below, below)
                    self.minimum = min(self.minimum, fraction)
                    self.samples += 1
                    self.last = dict(utc=utc(), memory_used_mib=used, memory_total_mib=total,
                                     fraction=fraction, gpu_util_percent=util, temperature_c=temp,
                                     power_w=power, below_80_seconds=below)
                    out.write(json.dumps(self.last) + "\n")
                    if below >= 480:
                        # Stop this workload before a continuous ten-minute violation.
                        self.abort.set()
                        atomic_json(self.output / "VRAM_ALERT.json", self.last)
                        os.kill(os.getpid(), signal.SIGTERM)
                        return
                except Exception as error:
                    out.write(json.dumps(dict(utc=utc(), monitor_error=str(error))) + "\n")
                    self.abort.set()
                if time.monotonic() >= self.end + 15:
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
                self.stop.wait(5)

    def summary(self):
        return dict(samples=self.samples, minimum_fraction=self.minimum,
                    max_continuous_below_80_seconds=self.max_below, last=self.last)


def fill_allocator(torch, fraction):
    """Keep reusable 128 MiB blocks cached, available to the real training graph."""
    total = torch.cuda.get_device_properties(0).total_memory
    target = int(total * fraction)
    blocks = []
    try:
        while torch.cuda.memory_reserved() < target:
            free, _ = torch.cuda.mem_get_info()
            if free < 512 * 1024**2:
                break
            blocks.append(torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda"))
    finally:
        del blocks
    return torch.cuda.memory_reserved() / total


def train_scene(torch, np, api, agent, model, optimizer, bundle, mean, std, stages, cost_weight, step):
    from torch.distributions import Categorical
    import torch.nn.functional as F

    agent.train()
    rgb = bundle["rgb"]
    used = torch.zeros((1, agent.num_modules), device="cuda")
    with torch.no_grad():
        initial = api.drivor_forward_rgb(model, rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
        prev_loss = api.differentiable_ranking_loss(initial, bundle["oracle_t"], bundle["comp_t"], bundle["sources"]).item()
    logps, values, entropies, rewards, losses = [], [], [], [], []
    module_counts = collections.Counter()
    for stage in range(stages):
        logits, params, value = agent.forward_policy_value(
            rgb.detach(), used, torch.tensor([stage / stages], device="cuda"))
        dist = Categorical(logits=logits)
        action = dist.sample()
        module = int(action.item())
        module_counts[api.ISP_MODULE_NAMES[module]] += 1
        edited = agent.apply_selected_module(rgb.detach(), module, params)
        scores = api.drivor_forward_rgb(model, edited, bundle["trajectories"], bundle["ego_token"], mean, std)
        loss = api.differentiable_ranking_loss(scores, bundle["oracle_t"], bundle["comp_t"], bundle["sources"])
        reward = prev_loss - loss.detach().item() - cost_weight * api.ISP_MODULE_COSTS[api.ISP_MODULE_NAMES[module]]
        brightness = edited.detach().mean().item()
        truncated = brightness < 0.05 or brightness > 0.95
        rewards.append(reward - float(truncated))
        logps.append(dist.log_prob(action))
        values.append(value)
        entropies.append(dist.entropy())
        losses.append(loss)
        used = used.clone()
        used[0, module] = 1
        rgb = edited
        prev_loss = loss.detach().item()
        if truncated:
            break
    returns, value = [], 0.0
    for reward in reversed(rewards):
        value = reward + 0.99 * value
        returns.insert(0, value)
    returns = torch.tensor(returns, device="cuda")
    value_pred = torch.cat(values)
    advantage = returns - value_pred.detach()
    loss = (-(torch.cat(logps) * advantage).mean()
            + 0.5 * F.smooth_l1_loss(value_pred, returns)
            + torch.stack(losses).mean() - 0.02 * torch.cat(entropies).mean())
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient = torch.nn.utils.clip_grad_norm_(agent.parameters(), 2.0)
    if not torch.isfinite(gradient):
        raise RuntimeError("Non-finite policy gradient")
    optimizer.step()
    return dict(loss=loss.item(), reward=sum(rewards), gradient_norm=gradient.item(),
                module_counts=dict(module_counts), step=step)


def main():
    args = args_parser().parse_args()
    if args.seconds < 60 or not 0.8 <= args.vram_target <= 0.97 or not 1 <= args.stages <= 10:
        raise ValueError("Require seconds >= 60, 0.8 <= vram-target <= 0.97, and 1..10 stages")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir
    start = time.monotonic()
    end = start + args.seconds
    monitor = Monitor(output, end)
    monitor.thread.start()
    state = dict(status="initializing", pid=os.getpid(), started_utc=utc(),
                 ends_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + args.seconds)))
    atomic_json(output / "status.json", state)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    signal.signal(signal.SIGINT, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    agents = {}
    try:
        import numpy as np
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required; CPU fallback is forbidden for this experiment")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        fraction = fill_allocator(torch, args.vram_target)
        print(f"VRAM allocator cache reserved {fraction:.1%}; live-tensor usage is reported separately", flush=True)

        from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths
        add_experiment_paths(ROOT)
        import train_adaptive_isp_drivor_gpu as api
        model = api.load_model().eval().requires_grad_(False)
        mean, std = api.IMAGENET_MEAN.cuda(), api.IMAGENET_STD.cuda()
        entries = json.loads((ROOT / "data/manifest.json").read_text())["scenes"]
        splits = {split: [e for e in entries if e["split"] == split] for split in ("train", "val", "test")}
        logs = {split: {e["log"] for e in rows} for split, rows in splits.items()}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if logs[a] & logs[b]:
                raise RuntimeError(f"Log overlap: {a}/{b}")
        # Preflight files, without opening held-out outcomes for model selection.
        for entry in entries:
            token = entry["token"]
            required = [SHARED_BANK_RUN_DIR / "candidate_bank" / f"{token}.npz",
                        SHARED_BANK_RUN_DIR / "metrics" / f"{token}_oracle.npz"]
            required += [ROOT / "data/sensor_blobs" / p for p in entry["images"].values()]
            if any(not path.is_file() for path in required):
                raise FileNotFoundError(f"Incomplete scene {token}")
        variants = {"global_accuracy": dict(per_camera_params=False, lambda_cost=0.0),
                    "per_camera_efficiency": dict(per_camera_params=True, lambda_cost=0.01)}
        protocol = dict(algorithm="AdaptiveISP RGB-domain adaptation to frozen DrivoR", seed=args.seed,
                        seconds=args.seconds, stages=args.stages, variants=variants,
                        n_scenes={k: len(v) for k, v in splits.items()},
                        split_logs={k: sorted(v) for k, v in logs.items()},
                        ooc_definition="all candidates non-native to DrivoR; not restricted to common OOC",
                        selection="validation quality OOC accuracy; log-disjoint test opened only after training",
                        budget_note="equal wall-clock interleaving; exploratory configurations, not isolated causal ablations",
                        vram_target=args.vram_target, vram_floor=0.8,
                        memory_note="nvidia-smi occupancy includes reusable allocator cache, not just live tensors",
                        gpu=torch.cuda.get_device_name(0), run_dir=str(SHARED_BANK_RUN_DIR))
        atomic_json(output / "protocol.json", protocol)
        for index, (name, config) in enumerate(variants.items()):
            torch.manual_seed(args.seed + index)
            agent = api.OnlineAdaptiveISPAgent(per_camera_params=config["per_camera_params"]).cuda()
            directory = output / name
            directory.mkdir()
            agents[name] = dict(agent=agent, optimizer=torch.optim.Adam(agent.parameters(), lr=3e-5),
                                steps=0, best=-math.inf, evaluations=[], directory=directory)

        # Store baseline metrics, plus per-scene results, for honest paired comparisons.
        baseline = []
        with torch.no_grad():
            for entry in splits["val"]:
                bundle = api.load_scene_bundle(entry, SHARED_BANK_RUN_DIR, model, mean, std)
                scores = api.drivor_forward_rgb(model, bundle["rgb"], bundle["trajectories"], bundle["ego_token"], mean, std)
                baseline.append(dict(token=entry["token"], log=entry["log"], **api.scene_eval_metrics(
                    scores.cpu().numpy(), bundle["oracle_np"], bundle["comp_np"], bundle["sources"])))
        atomic_json(output / "validation_clean.json", baseline)
        print("Preflight complete:", protocol["n_scenes"], flush=True)
        train_end = end - min(300, args.seconds * 0.2)
        next_val = min(start + 300, train_end)
        cache = {}
        rng = np.random.default_rng(args.seed)
        order = list(rng.permutation(len(splits["train"])))
        round_index = 0
        state["status"] = "training"
        with (output / "training.jsonl").open("a", buffering=1) as history:
            while time.monotonic() < train_end:
                if monitor.abort.is_set():
                    raise RuntimeError("GPU monitoring failed or VRAM threshold violated")
                if not order:
                    order = list(rng.permutation(len(splits["train"])))
                entry = splits["train"][int(order.pop())]
                token = entry["token"]
                if token not in cache:
                    cache[token] = api.load_scene_bundle(entry, SHARED_BANK_RUN_DIR, model, mean, std)
                for name, variant in agents.items():
                    if time.monotonic() >= train_end:
                        break
                    result = train_scene(torch, np, api, variant["agent"], model, variant["optimizer"],
                                         cache[token], mean, std, args.stages,
                                         variants[name]["lambda_cost"], variant["steps"] + 1)
                    variant["steps"] += 1
                    history.write(json.dumps(dict(utc=utc(), variant=name, token=token, **result)) + "\n")
                round_index += 1
                if round_index % 5 == 0:
                    fill_allocator(torch, args.vram_target)
                    for variant in agents.values():
                        torch.save(variant["agent"].state_dict(), variant["directory"] / "last.pt")
                    state.update(utc=utc(), steps={k: v["steps"] for k, v in agents.items()},
                                 seconds_remaining=max(0, end - time.monotonic()), gpu=monitor.last,
                                 live_tensor_gib=torch.cuda.memory_allocated() / 1024**3,
                                 reserved_gib=torch.cuda.memory_reserved() / 1024**3)
                    atomic_json(output / "status.json", state)
                    print(json.dumps(state), flush=True)
                if time.monotonic() >= next_val and time.monotonic() < train_end - 60:
                    for name, variant in agents.items():
                        evaluation = api.evaluate_split(variant["agent"], model, splits["val"],
                                                        SHARED_BANK_RUN_DIR, mean, std, args.stages)
                        quality = evaluation["stages"][f"stage_{args.stages}"]["quality_ooc_acc"]
                        record = dict(utc=utc(), steps=variant["steps"], metrics=evaluation)
                        variant["evaluations"].append(record)
                        atomic_json(variant["directory"] / "validation.json", variant["evaluations"])
                        if math.isfinite(quality) and quality > variant["best"]:
                            variant["best"] = quality
                            torch.save(variant["agent"].state_dict(), variant["directory"] / "best_val.pt")
                        print(f"VAL {name} steps={variant['steps']} quality={quality:.6f}", flush=True)
                    next_val = time.monotonic() + 300

        state["status"] = "final_evaluation"
        atomic_json(output / "status.json", state)
        final = {}
        # Freeze every configuration before any test outcomes are loaded.
        for name, variant in agents.items():
            torch.save(variant["agent"].state_dict(), variant["directory"] / "last.pt")
            if not (variant["directory"] / "best_val.pt").exists():
                val = api.evaluate_split(variant["agent"], model, splits["val"], SHARED_BANK_RUN_DIR,
                                         mean, std, args.stages)
                atomic_json(variant["directory"] / "fallback_validation.json", val)
                torch.save(variant["agent"].state_dict(), variant["directory"] / "best_val.pt")
            variant["agent"].load_state_dict(torch.load(variant["directory"] / "best_val.pt", weights_only=True))
        atomic_json(output / "selection_frozen.json", dict(utc=utc(), variants=list(agents),
                    training_steps={k: v["steps"] for k, v in agents.items()}))
        for name, variant in agents.items():
            if time.monotonic() > end - 30:
                final[name] = dict(status="not_evaluated_within_budget")
                continue
            metrics = api.evaluate_split(variant["agent"], model, splits["test"], SHARED_BANK_RUN_DIR,
                                         mean, std, args.stages)
            final[name] = dict(training_steps=variant["steps"], test=metrics)
            atomic_json(variant["directory"] / "test.json", final[name])
        atomic_json(output / "results.json", final)
        # Use remaining budget for deployment-cost measurements on training scenes.
        timing = collections.defaultdict(list)
        state["status"] = "latency_measurement"
        atomic_json(output / "status.json", state)
        bundle = next(iter(cache.values()))
        with torch.no_grad():
            while time.monotonic() < end:
                for name, variant in agents.items():
                    if time.monotonic() >= end:
                        break
                    agent = variant["agent"].eval()
                    torch.cuda.synchronize()
                    tick = time.monotonic()
                    rgb, used = bundle["rgb"], torch.zeros((1, agent.num_modules), device="cuda")
                    for stage in range(args.stages):
                        logits, params, _ = agent.forward_policy_value(rgb, used, torch.tensor([stage / args.stages], device="cuda"))
                        module = int(logits.argmax(-1).item())
                        rgb = agent.apply_selected_module(rgb, module, params)
                        used[0, module] = 1
                    api.drivor_forward_rgb(model, rgb, bundle["trajectories"], bundle["ego_token"], mean, std)
                    torch.cuda.synchronize()
                    timing[name].append(time.monotonic() - tick)
                if sum(map(len, timing.values())) % 20 == 0:
                    atomic_json(output / "latency.json", {k: dict(n=len(v), median_seconds=float(np.median(v)),
                                p95_seconds=float(np.percentile(v, 95))) for k, v in timing.items()})
        state["status"] = "completed"
        state["elapsed_seconds"] = time.monotonic() - start
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        (output / "error.txt").write_text(traceback.format_exc())
        for variant in agents.values():
            try:
                import torch
                torch.save(variant["agent"].state_dict(), variant["directory"] / "interrupted.pt")
            except Exception:
                pass
        raise
    finally:
        monitor.stop.set()
        monitor.thread.join(timeout=9)
        state.update(finished_utc=utc(), monitoring=monitor.summary())
        atomic_json(output / "status.json", state)
        print(json.dumps(state), flush=True)


if __name__ == "__main__":
    main()
