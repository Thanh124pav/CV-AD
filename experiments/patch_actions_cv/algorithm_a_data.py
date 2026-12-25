"""Join the immutable W&B image split with local trajectory supervision."""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RUN = ROOT / "runs/algorithm_a_20261225"
DATA = ROOT / "data/cv_ad_a_image_patch_actions_v2"
EXPANDED = ROOT / "runs/cv_deep_20261209/independent_logs_20261213"
PAPER = ROOT / "runs/cv_deep_20261209/paper_visual_interactions_20261211"
CAMS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")
SCORE_KEYS = ("no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
              "time_to_collision_within_bound", "ego_progress", "comfort")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def prepare():
    release = DATA / "releases" / (DATA / "CURRENT").read_text().strip()
    index = {}
    for root in (PAPER, EXPANDED):
        for entry in json.loads((root / "data/manifest.json").read_text())["scenes"]:
            index[entry["token"]] = (root, entry)
    result = []
    for split in ("train", "val"):
        for line in (release / "manifests" / f"{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if not row["quality_supervision_mask"]:
                continue
            root, entry = index[row["token"]]
            result.append(dict(token=row["token"], split=split, log=row["log"],
                session=row["recording_session"], source_split=entry["split"], source_root=str(root),
                images={c: str(DATA / row["images"][c]["path"]) for c in CAMS},
                bank=str(root / "banks" / f"{row['token']}.npz"),
                oracle=str(root / "oracle" / entry["split"] / f"{row['token']}.npz"),
                config=str(release / row["configurations"]), label=str(release / row["label"])))
    for entry in json.loads((EXPANDED / "data/manifest.json").read_text())["scenes"]:
        if entry["split"] != "test":
            continue
        result.append(dict(token=entry["token"], split="test", log=entry["log"],
            session=entry["session"], source_split="test", source_root=str(EXPANDED),
            images={c: str(ROOT / "data/sensor_blobs" / entry["images"][c]) for c in CAMS},
            bank=str(EXPANDED / "banks" / f"{entry['token']}.npz"),
            oracle=str(EXPANDED / "oracle/test" / f"{entry['token']}.npz")))
    for row in result:
        for path in list(row["images"].values()) + [row["bank"], row["oracle"]]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
    sessions = {split: {r["session"] for r in result if r["split"] == split} for split in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if sessions[a] & sessions[b]:
            raise RuntimeError(f"Recording-session overlap {a}/{b}: {sessions[a] & sessions[b]}")
    dump(RUN / "manifest.json", dict(scenes=result,
        counts={s: sum(r["split"] == s for r in result) for s in sessions},
        sessions={s: sorted(v) for s, v in sessions.items()},
        selection="W&B v2 train/val unchanged; source-test excluded from fitting and selection; source-test previously used in historical studies, not a newly collected blind cohort"))
    print("PREPARED", {s: sum(r["split"] == s for r in result) for s in sessions}, flush=True)


def reserve_global(torch, target=0.90):
    """Respect other processes: reserve only the missing share of global occupancy."""
    blocks = []
    try:
        while True:
            free, total = torch.cuda.mem_get_info()
            if 1 - free / total >= target or free < 2 * 1024**3:
                break
            blocks.append(torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda"))
    finally:
        del blocks


def extract():
    import numpy as np
    import torch
    from PIL import Image
    import torch.nn.functional as F
    from src.utils.paths import add_experiment_paths
    add_experiment_paths(ROOT)
    from build_bank import load_model, corridor_weights, pooled_features
    from run_isp_budget import Monitor
    torch.set_num_threads(4)
    monitor = Monitor(RUN, time.monotonic() + 3600)
    monitor.thread.start()
    try:
        reserve_global(torch)
        model = load_model().eval().requires_grad_(False)
        capture = {}
        handle = model.scorer.register_forward_hook(lambda m, args, out: capture.update(out[0]))
        vit = model.image_backbone.model.lora_vit
        def patch_hook(module, inputs, output):
            y = F.layer_norm(output, (output.shape[-1],))
            prefix = 16 + vit.num_prefix_tokens
            gh, gw = vit.patch_embed.grid_size
            patches = y[:, prefix:].reshape(4, gh, gw, -1).permute(0, 3, 1, 2)
            capture["patches"] = F.adaptive_avg_pool2d(patches, (12, 21)).flatten(2).transpose(1, 2)
        patch_handle = vit.blocks[-1].register_forward_hook(patch_hook)
        mean = torch.tensor([.485, .456, .406], device="cuda")[None, None, :, None, None]
        std = torch.tensor([.229, .224, .225], device="cuda")[None, None, :, None, None]
        entries = json.loads((RUN / "manifest.json").read_text())["scenes"]
        (RUN / "features").mkdir(exist_ok=True)
        replay = []
        with torch.inference_mode():
            for i, row in enumerate(entries):
                target = RUN / "features" / f"{row['token']}.npz"
                if target.exists():
                    continue
                bank = np.load(row["bank"])
                rgb = np.stack([np.asarray(Image.open(row["images"][c]).convert("RGB").resize((1148, 672))).copy().transpose(2, 0, 1) for c in CAMS])
                image = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float32)[None] / 255
                image = (image - mean) / std
                memory = model.image_backbone(image, model.scene_embeds)
                patches = capture.pop("patches")
                trajectories = torch.from_numpy(bank["trajectories"]).float().cuda()[None]
                ego = torch.from_numpy(bank["ego"][-1]).float().cuda()[None]
                ego_token = model.hist_encoding(ego)[:, None]
                score = model._score_trajectories(trajectories, memory, ego_token)[0]
                logits = torch.stack([capture[k][0] for k in SCORE_KEYS], -1)
                weights = corridor_weights(trajectories[0], bank["ks"], bank["rts"])
                global_, local, _ = pooled_features(patches, weights)
                error = float(np.max(np.abs(score.cpu().numpy() - bank["baseline"])))
                if error > 1e-3:
                    raise RuntimeError(f"Frozen scorer replay mismatch {row['token']}: {error}")
                replay.append(error)
                with target.with_suffix(".partial").open("wb") as f:
                    np.savez_compressed(f, global_features=global_.cpu().half().numpy(),
                        local_features=local.cpu().half().numpy(), patches=patches.cpu().half().numpy(),
                        memory=memory[0].cpu().half().numpy(), logits=logits.cpu().numpy(), baseline=score.cpu().numpy())
                target.with_suffix(".partial").replace(target)
                capture.clear()
                reserve_global(torch)
                if (i + 1) % 10 == 0:
                    dump(RUN / "status.json", dict(status="extracting", scenes_done=i + 1, total=len(entries), gpu=monitor.last))
                    print("EXTRACT", i + 1, len(entries), row["split"], "replay", error, flush=True)
        handle.remove(); patch_handle.remove()
        dump(RUN / "extraction.json", dict(scenes=len(entries), completed=len(list((RUN / "features").glob("*.npz"))),
            max_frozen_score_replay_error=max(replay, default=0), note="No test oracle labels opened during feature extraction"))
    finally:
        monitor.stop.set(); monitor.thread.join(timeout=9)
        dump(RUN / "extraction_gpu_summary.json", monitor.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["prepare", "extract"])
    args = p.parse_args()
    {"prepare": prepare, "extract": extract}[args.phase]()
