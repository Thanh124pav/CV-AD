"""Paired camera-to-plan AdaptiveISP benchmark with fresh CEM and NAVSIM PDMS.

Predict and oracle phases use separate interpreters: the portable DrivoR and
official NAVSIM packages both use the top-level package name ``navsim``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
METHODS = ("original", "global_accuracy", "per_camera_efficiency")
SEEDS = (2, 3, 5)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest():
    return json.loads((ROOT / "data/manifest.json").read_text())["scenes"]


def predict(args):
    import numpy as np
    import torch
    from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths
    add_experiment_paths(ROOT)
    from run_isp_budget import Monitor, fill_allocator

    output = args.output_dir
    monitor = Monitor(output, time.monotonic() + 1800)
    monitor.thread.start()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        fill_allocator(torch, 0.92)
        import train_adaptive_isp_drivor_gpu as api
        from build_bank import dcs, image_input, load_model
        from navsim.agents.utils import cem_utils as cu
        torch.set_num_threads(4)
        model = load_model().eval().requires_grad_(False)
        mean, std = api.IMAGENET_MEAN.cuda(), api.IMAGENET_STD.cuda()
        agents = {"original": None}
        checkpoint_hashes = {}
        for name in METHODS[1:]:
            checkpoint = args.checkpoints / name / "best_val.pt"
            agent = api.OnlineAdaptiveISPAgent(per_camera_params=name == "per_camera_efficiency").cuda()
            agent.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True))
            agents[name] = agent.eval().requires_grad_(False)
            checkpoint_hashes[name] = sha256(checkpoint)
        capture = {}
        hook = model.image_backbone.register_forward_hook(lambda module, inputs, result: capture.update(memory=result))

        @torch.inference_mode()
        def pipeline(image, ego, method, seed):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            modules = []
            if agents[method] is None:
                normalized = image
            else:
                agent = agents[method]
                rgb = (image * std + mean).clamp(0, 1)
                used = torch.zeros((1, agent.num_modules), device="cuda")
                for stage in range(5):
                    logits, params, _ = agent.forward_policy_value(
                        rgb, used, torch.tensor([stage / 5], device="cuda"))
                    module = int(logits.argmax(-1).item())
                    modules.append(api.ISP_MODULE_NAMES[module])
                    rgb = agent.apply_selected_module(rgb, module, params)
                    used[0, module] = 1
                normalized = (rgb - mean) / std
            torch.cuda.synchronize()
            after_isp = time.perf_counter()
            native_output = model({"image": normalized, "ego_status": ego})
            native, anchor = native_output["proposals"], native_output["trajectory"]
            memory = capture.pop("memory")
            torch.cuda.synchronize()
            after_native = time.perf_counter()
            hist = ego.flatten(-2) if model._config.full_history_status else ego[:, -1]
            ego_token = model.hist_encoding(hist)[:, None]
            score = lambda trajectories: model._score_trajectories(trajectories, memory, ego_token)
            speed, past_a, past_omega = dcs._boundary_from_ego_status(ego, 0.5)
            # Reset immediately before sampling, matching the canonical baseline.
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            cem, cem_score, _ = cu.cem_optimize(
                score, native, speed, past_a, past_omega, init_traj=anchor,
                num_iterations=5, num_samples=64, num_elites=8,
                dt=0.5, comfort_weight=0.05, anchor_weight=0.5)
            anchor_score = score(anchor[:, None]).squeeze(1) - 0.05 * cu.comfort_cost_from_traj(
                anchor[:, None], speed, past_a, past_omega, 0.5).squeeze(1)
            use_cem = cem_score > anchor_score
            selected = torch.where(use_cem[:, None, None], cem, anchor)
            trajectory = selected[0].cpu().numpy()
            torch.cuda.synchronize()
            finish = time.perf_counter()
            timing = dict(isp_ms=(after_isp - begin) * 1000,
                          native_generator_and_scorer_ms=(after_native - after_isp) * 1000,
                          search_and_selection_ms=(finish - after_native) * 1000,
                          camera_rgb_to_trajectory_ms=(finish - begin) * 1000)
            return dict(trajectory=trajectory, native=native[0].cpu().numpy(),
                        anchor=anchor[0].cpu().numpy(), use_cem=bool(use_cem.item()),
                        timing=timing, modules=modules)

        entries = [e for e in manifest() if e["split"] == "test"]
        training = next(e for e in manifest() if e["split"] == "train")
        for entry in entries:
            path = SHARED_BANK_RUN_DIR / "v2_cache_paths" / f"{entry['token']}.json"
            cache = Path(json.loads(path.read_text())["metric_cache"])
            if not cache.is_file():
                raise FileNotFoundError(cache)
        protocol = dict(started_utc=utc(), methods=list(METHODS), seeds=list(SEEDS),
                        n_scenes=len(entries), n_logs=len({e["log"] for e in entries}),
                        checkpoint_sha256=checkpoint_hashes,
                        scope="NAVSIM-v2 raw single-stage PDMS; LogReplayTrafficAgents; human_penalty_filter=False; not EPDMS or multi-step closed-loop",
                        pipeline="four-camera RGB -> optional 5-stage ISP -> fresh native generator and scorer -> CEM -> symmetric anchor vote -> trajectory -> PDMS simulator",
                        generator="fresh image-dependent proposals and native anchor for every method; no fixed-bank replay",
                        cem=dict(iterations=5, samples=64, elites=8, dt=0.5, comfort_weight=0.05, anchor_weight=0.5),
                        selection="existing validation-selected checkpoints, no end-to-end outcome tuning",
                        cohort_note="same 39 development test scenes previously inspected for fixed-bank metrics; exploratory downstream follow-up",
                        latency="batch 1, warm model; RGB already on GPU; includes ISP, normalization, native generation/scoring, CEM, vote, trajectory D2H; excludes offline JPEG/log loading and oracle simulation",
                        latency_order="method order rotated across scenes and seeds; two warmups per method on a training scene",
                        gpu=torch.cuda.get_device_name(0), numpy=np.__version__, torch=torch.__version__,
                        vram_note="occupancy includes allocator cache; peak allocated also includes temporary reservation blocks, not model working tensors alone")
        dump(output / "protocol.json", protocol)
        warm_bank = np.load(SHARED_BANK_RUN_DIR / "candidate_bank" / f"{training['token']}.npz")
        warm_image, _, _ = image_input(training)
        warm_ego = torch.from_numpy(warm_bank["ego"]).float().cuda()[None]
        for _ in range(2):
            for method in METHODS:
                pipeline(warm_image, warm_ego, method, SEEDS[0])
        checks = []
        (output / "predictions").mkdir(exist_ok=True)
        with (output / "timings.jsonl").open("w", buffering=1) as times:
            for index, entry in enumerate(entries):
                if monitor.abort.is_set():
                    raise RuntimeError("VRAM monitoring failed")
                token = entry["token"]
                io_start = time.perf_counter()
                bank = np.load(SHARED_BANK_RUN_DIR / "candidate_bank" / f"{token}.npz")
                image, _, _ = image_input(entry)
                ego = torch.from_numpy(bank["ego"]).float().cuda()[None]
                torch.cuda.synchronize()
                io_ms = (time.perf_counter() - io_start) * 1000
                names, trajectories, anchors, natives = [], [], [], []
                for seed_index, seed in enumerate(SEEDS):
                    rotation = (index + seed_index) % len(METHODS)
                    order = METHODS[rotation:] + METHODS[:rotation]
                    for method in order:
                        result = pipeline(image, ego, method, seed)
                        names.append(f"{method}_seed{seed}")
                        trajectories.append(result["trajectory"])
                        anchors.append(result["anchor"])
                        natives.append(result["native"])
                        times.write(json.dumps(dict(token=token, log=entry["log"], method=method,
                                        seed=seed, offline_input_loading_ms=io_ms,
                                        use_cem=result["use_cem"], modules=result["modules"],
                                        **result["timing"])) + "\n")
                        if method == "original" and seed == 2:
                            replay = dict(token=token,
                                          native_max_abs_error=float(np.abs(result["native"] - bank["native"]).max()),
                                          anchor_max_abs_error=float(np.abs(result["anchor"] - bank["anchor"]).max()),
                                          selected_max_abs_error=float(np.abs(result["trajectory"] - bank["toad"]).max()))
                            checks.append(replay)
                            if replay["native_max_abs_error"] > 1e-4 or replay["anchor_max_abs_error"] > 1e-4:
                                raise RuntimeError(f"Clean native baseline replay mismatch: {replay}")
                target = output / "predictions" / f"{token}.npz"
                with target.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f, names=np.array(names), trajectories=np.array(trajectories),
                                        anchors=np.array(anchors), native_proposals=np.array(natives))
                target.with_suffix(".partial").replace(target)
                fill_allocator(torch, 0.92)
                dump(output / "status.json", dict(status="predicting", utc=utc(), scenes_done=index + 1,
                                                   total_scenes=len(entries), gpu=monitor.last))
                print("PREDICT", index + 1, token, flush=True)
        hook.remove()
        dump(output / "baseline_replay.json", checks)
        dump(output / "predictions_frozen.json", dict(utc=utc(), checkpoint_sha256=checkpoint_hashes,
             prediction_sha256={e["token"]: sha256(output / "predictions" / f"{e['token']}.npz") for e in entries}))
        dump(output / "memory.json", dict(peak_allocated_including_reservation_gib=torch.cuda.max_memory_allocated() / 1024**3,
                                          peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3,
                                          note="Peak allocated includes temporary reservation blocks; it does not isolate model working tensors."))
    finally:
        monitor.stop.set()
        monitor.thread.join(timeout=9)
        dump(output / "gpu_summary.json", monitor.summary())


def oracle_scene(task):
    output_string, entry = task
    import lzma
    import pickle
    import numpy as np
    from src.utils.paths import SHARED_BANK_RUN_DIR, add_experiment_paths
    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate
    # Detect the numerically broken historical NumPy setup before opening labels.
    a = np.random.default_rng(2026).normal(size=(12, 8))
    if not np.allclose(a @ np.linalg.pinv(a) @ a, a, atol=1e-10):
        raise RuntimeError("NumPy pseudoinverse sanity check failed")
    output = Path(output_string)
    token = entry["token"]
    cache_path = json.loads((SHARED_BANK_RUN_DIR / "v2_cache_paths" / f"{token}.json").read_text())["metric_cache"]
    with lzma.open(cache_path, "rb") as f:
        cache = pickle.load(f)
    frozen = json.loads((output / "predictions_frozen.json").read_text())
    path = output / "predictions" / f"{token}.npz"
    if sha256(path) != frozen["prediction_sha256"][token]:
        raise RuntimeError("Predictions changed after freezing")
    with np.load(path) as prediction:
        result = evaluate(cache, prediction["trajectories"], check=True)
        target = output / "oracle" / f"{token}.npz"
        with target.with_suffix(".partial").open("wb") as f:
            np.savez_compressed(f, names=prediction["names"], **result)
        target.with_suffix(".partial").replace(target)
    return token


def oracle(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    output = args.output_dir
    (output / "oracle").mkdir(exist_ok=True)
    entries = [e for e in manifest() if e["split"] == "test"]
    dump(output / "outcome_opening.json", dict(utc=utc(), frozen_manifest_sha256=sha256(output / "predictions_frozen.json")))
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        tasks = [pool.submit(oracle_scene, (str(output), e)) for e in entries]
        for index, future in enumerate(as_completed(tasks)):
            token = future.result()
            dump(output / "status.json", dict(status="oracle_evaluation", utc=utc(),
                                               scenes_done=index + 1, total_scenes=len(entries)))
            print("ORACLE", index + 1, token, flush=True)


def report(args):
    import numpy as np
    output = args.output_dir
    entries = [e for e in manifest() if e["split"] == "test"]
    per_scene, per_seed = [], []
    for entry in entries:
        with np.load(output / "oracle" / f"{entry['token']}.npz") as result:
            for method in METHODS:
                indices = [i for i, name in enumerate(result["names"]) if str(name).rsplit("_seed", 1)[0] == method]
                if len(indices) != len(SEEDS):
                    raise RuntimeError("Incomplete method/seed coverage")
                scores, components = result["oracle"][indices], result["components"][indices]
                per_scene.append(dict(token=entry["token"], log=entry["log"], method=method,
                                      pdms=float(scores.mean()), zero_multiplier_rate=float((components[:, :4].prod(-1) == 0).mean()),
                                      collision_failure_rate=float((components[:, 0] < 1).mean()),
                                      drivable_area_failure_rate=float((components[:, 1] < 1).mean()),
                                      direction_failure_rate=float((components[:, 2] < 1).mean()),
                                      traffic_light_failure_rate=float((components[:, 3] < 1).mean()),
                                      progress=float(components[:, 4].mean()), ttc=float(components[:, 5].mean()),
                                      lane_keeping=float(components[:, 6].mean()), history_comfort=float(components[:, 7].mean())))
                for i in indices:
                    per_seed.append(dict(token=entry["token"], log=entry["log"], method=method,
                                         seed=int(str(result["names"][i]).rsplit("_seed", 1)[1]), pdms=float(result["oracle"][i])))
    baseline = {r["token"]: r for r in per_scene if r["method"] == "original"}
    timing = [json.loads(line) for line in (output / "timings.jsonl").read_text().splitlines()]
    summary = {}
    for method in METHODS:
        rows = [r for r in per_scene if r["method"] == method]
        logs = sorted({r["log"] for r in rows})
        differences = np.array([r["pdms"] - baseline[r["token"]]["pdms"] for r in rows])
        grouped_sum = np.array([sum(d for r, d in zip(rows, differences) if r["log"] == log) for log in logs])
        grouped_n = np.array([sum(r["log"] == log for r in rows) for log in logs])
        draws = np.random.default_rng(20261225).integers(len(logs), size=(4000, len(logs)))
        bootstrap = grouped_sum[draws].sum(1) / grouped_n[draws].sum(1)
        times = [r for r in timing if r["method"] == method]
        summary[method] = dict(n_scenes=len(rows), n_logs=len(logs), seeds=list(SEEDS),
                               **{key: float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ("token", "log", "method")},
                               paired_pdms_delta=float(differences.mean()),
                               paired_log_bootstrap_ci95=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                               scene_win_tie_loss=[int((differences > 1e-8).sum()), int((np.abs(differences) <= 1e-8).sum()), int((differences < -1e-8).sum())],
                               latency={key: dict(n=len(times), median=float(np.median([r[key] for r in times])),
                                                   p95=float(np.percentile([r[key] for r in times], 95)))
                                        for key in ("isp_ms", "native_generator_and_scorer_ms", "search_and_selection_ms", "camera_rgb_to_trajectory_ms")},
                               use_cem_rate=float(np.mean([r["use_cem"] for r in times])))
    result = dict(utc=utc(), summary=summary, per_scene=per_scene, per_seed=per_seed,
                  scope="Exploratory downstream follow-up, 39 scenes / 3 reused test logs, 3 paired seeds; raw single-stage PDMS; cluster intervals unstable with only 3 logs")
    dump(output / "results.json", result)
    lines = ["# AdaptiveISP end-to-end: RGB → quỹ đạo → PDMS", "",
             "39 scene test / 3 log, ba seed CEM 2, 3, 5. Checkpoint chọn bằng validation từ lượt huấn luyện trước; không chọn lại theo kết quả end-to-end.", "",
             "Mỗi phương pháp sinh mới proposals và anchor từ ảnh của chính phương pháp đó, chạy CEM 5×64 / 8 elite và chọn quỹ đạo. Đánh giá NAVSIM-v2 raw single-stage PDMS với log-replay traffic, human filter tắt. Đây chưa phải EPDMS hoặc mô phỏng lái xe closed-loop nhiều bước.", "",
             "| Phương pháp | PDMS ×100 ↑ | Δ so với ảnh gốc | CI95 theo log | Tỷ lệ invalid ↓ | RGB→quỹ đạo median / p95 (ms) |",
             "|---|---:|---:|---:|---:|---:|"]
    for method, value in summary.items():
        lo, hi = value["paired_log_bootstrap_ci95"]
        latency = value["latency"]["camera_rgb_to_trajectory_ms"]
        lines.append(f"| {method} | {value['pdms']*100:.3f} | {value['paired_pdms_delta']*100:+.3f} | [{lo*100:+.3f}, {hi*100:+.3f}] | {value['zero_multiplier_rate']*100:.2f}% | {latency['median']:.2f} / {latency['p95']:.2f} |")
    lines += ["", "CI dùng paired bootstrap 4.000 lần theo log, sau khi lấy trung bình ba seed trong từng scene. Ba log quá ít để khẳng định khả năng tổng quát hóa.", "",
              "Độ trễ batch 1, model đã warmup, đầu vào RGB sẵn trên GPU, gồm ISP/normalization, sinh quỹ đạo/chấm điểm, CEM, vote và copy quỹ đạo về CPU. Không gồm đọc JPEG/log offline hoặc thời gian mô phỏng oracle. Các thành phần độ trễ và thời gian đọc dữ liệu được lưu trong timings.jsonl.", "",
              "VRAM trong GPU phase gồm allocator cache tái sử dụng, được theo dõi mỗi 5 giây. CPU oracle chạy sau khi GPU phase kết thúc.", "",
              "Chi tiết: results.json, protocol.json, baseline_replay.json, predictions_frozen.json, outcome_opening.json, gpu_samples.jsonl và memory.json.", ""]
    (output / "REPORT_VI.md").write_text("\n".join(lines))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "runs/adaptive_isp_1h_20261225/full_1105")
    parser.add_argument("--phase", choices=("all", "predict", "oracle", "report"), default="all")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.phase != "all":
        dict(predict=predict, oracle=oracle, report=report)[args.phase](args)
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started, tick = utc(), time.monotonic()
    try:
        with (args.output_dir / "pipeline.log").open("w", buffering=1) as log:
            for phase in ("predict", "oracle", "report"):
                print("START", phase, utc(), flush=True)
                command = [sys.executable, "-u", str(Path(__file__).resolve()), "--output-dir", str(args.output_dir),
                           "--checkpoints", str(args.checkpoints), "--phase", phase]
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        dump(args.output_dir / "status.json", dict(status="completed", started_utc=started,
             finished_utc=utc(), elapsed_seconds=time.monotonic() - tick))
        print("COMPLETED", args.output_dir, utc(), flush=True)
    except BaseException as error:
        dump(args.output_dir / "status.json", dict(status="failed", started_utc=started, utc=utc(), error=repr(error)))
        raise


if __name__ == "__main__":
    main()
