"""Small image refiner trained on blur/sharpen decision sensitivity.

Probe uses fixed 577 trajectory proposals and current images only. Train uses
train-scene sensitivity targets; validation selects the small CNN checkpoint.
Evaluation keeps the original scorer, trajectories and oracle labels fixed.
"""
from common import *
from build_bank import load_model, image_input
from torch import nn
import torch.nn.functional as F
import argparse
import hashlib

OUT = R / 'decision_feature_refiner_v2_20261211'
GRID = (2, 3)
MEAN = torch.tensor([.485, .456, .406], device='cuda')[None, None, :, None, None]
STD = torch.tensor([.229, .224, .225], device='cuda')[None, None, :, None, None]


def rgb_and_blur(image):
    rgb = (image * STD + MEAN).clamp(0, 1)
    x = rgb[0]
    blurred = F.avg_pool2d(F.pad(x, (3, 3, 3, 3), mode='reflect'), 7, stride=1)[None]
    return rgb, blurred


def descriptors(rgb, blurred, representation):
    # Appearance, contrast and local sharpness; no labels, gradients or plans.
    x = rgb[0]
    local = F.avg_pool2d(x, 7, stride=1, padding=3)
    channels = torch.cat([x, (x - local).abs().mean(1, keepdim=True),
                          (x - blurred[0]).abs().mean(1, keepdim=True)], 1)
    pooled = F.adaptive_avg_pool2d(channels, GRID)
    camera = F.one_hot(torch.arange(4, device=x.device), 4).float()[:, :, None, None]
    return torch.cat([pooled, camera.expand(-1, -1, *GRID), representation], 1)


def edited_image(rgb, blurred, weights, mode='sharp'):
    # Bilinear masks keep region boundaries from becoming a second edge cue.
    gate = F.interpolate(weights[:, None], size=rgb.shape[-2:], mode='bilinear',
                         align_corners=False)[None]
    if mode == 'blur':
        output = rgb * (1 - gate) + blurred * gate
    else:
        output = rgb + .6 * gate * (rgb - blurred)
    return (output.clamp(0, 1) - MEAN) / STD


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(393, 16, 1),
                                 nn.GELU(), nn.Conv2d(16, 16, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(16, 2, 1))

    def forward(self, features):
        if features.ndim == 5:
            batch, cameras = features.shape[:2]
            result = self.net(features.flatten(0, 1))
            return result.reshape(batch, cameras, 2, *GRID).transpose(1, 2)
        return self.net(features)


def score(model, image, trajectories, ego):
    scene = model.image_backbone(image, model.scene_embeds.repeat(1, 1, 1, 1))
    history = model.hist_encoding(ego)[:, None]
    return model._score_trajectories(trajectories, scene, history)[0].float()


def clean_with_representation(model, image, trajectories, ego):
    enc = model.image_backbone
    vit = enc.model.lora_vit
    captured = {}
    handle = vit.blocks[8].register_forward_hook(
        lambda module, args, output: captured.update(tokens=output.detach()))
    try:
        clean = score(model, image, trajectories, ego)
    finally:
        handle.remove()
    start = enc.num_prefix_tokens + vit.num_prefix_tokens
    gh, gw = vit.patch_embed.grid_size
    patches = captured['tokens'][:, start:].reshape(4, gh, gw, -1).permute(0, 3, 1, 2)
    representation = F.adaptive_avg_pool2d(patches.float(), GRID)
    representation = F.layer_norm(representation.permute(0, 2, 3, 1),
                                  (representation.shape[1],)).permute(0, 3, 1, 2)
    return clean, representation


def scene_inputs(e):
    bank = np.load(OLD / 'candidate_bank' / f"{e['token']}.npz")
    image, _, _ = image_input(e)
    trajectories = torch.from_numpy(bank['trajectories'])[None].cuda()
    ego = torch.from_numpy(bank['ego'][-1])[None].cuda()
    return bank, image, trajectories, ego


def probe(rows):
    (OUT / 'probes').mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_model().eval().requires_grad_(False)
    for i, e in enumerate(rows):
        target = OUT / 'probes' / f"{e['token']}.npz"
        if target.exists():
            continue
        bank, image, trajectories, ego = scene_inputs(e)
        rgb, blurred = rgb_and_blur(image)
        with torch.inference_mode():
            clean, representation = clean_with_representation(model, image, trajectories, ego)
            features = descriptors(rgb, blurred, representation)
            assert float((clean - torch.from_numpy(bank['baseline']).cuda()).abs().max()) < 2e-4
            top = clean.topk(8).indices
            margins = clean[top] - clean[top[0]]
            responses = []
            potential = torch.zeros((4, *GRID), device='cuda')
            for camera in range(4):
                for row in range(GRID[0]):
                    for col in range(GRID[1]):
                        mask = torch.zeros((4, *GRID), device='cuda')
                        mask[camera, row, col] = 1
                        variants = []
                        for kind in ('blur', 'sharp'):
                            pred = score(model, edited_image(rgb, blurred, mask, kind),
                                         trajectories, ego)
                            variants.append(pred.cpu().numpy())
                            changed = (pred[top] - pred[top[0]] - margins).abs()
                            potential[camera, row, col] += changed.mean() / (clean[top].std() + 1e-5)
                            potential[camera, row, col] += .25 * (pred.argmax() != clean.argmax()).float()
                        responses.append(variants)
            # Explicitly measure a neighboring pair's non-additive score effect.
            order = potential.flatten().argsort(descending=True)
            first = int(order[0])
            cam, row, col = np.unravel_index(first, (4, *GRID))
            neighbors = [(cam, r, c) for r, c in
                         [(row-1, col), (row+1, col), (row, col-1), (row, col+1)]
                         if 0 <= r < GRID[0] and 0 <= c < GRID[1]]
            second = max(neighbors, key=lambda p: float(potential[p]))
            pair = torch.zeros_like(potential)
            pair[cam, row, col] = pair[second] = 1
            both = score(model, edited_image(rgb, blurred, pair), trajectories, ego)
            first_id = np.ravel_multi_index((cam, row, col), (4, *GRID))
            second_id = np.ravel_multi_index(second, (4, *GRID))
            response = np.asarray(responses)
            synergy = both - torch.from_numpy(response[first_id, 1]).cuda() - \
                      torch.from_numpy(response[second_id, 1]).cuda() + clean
            result = dict(features=features.cpu().numpy(), potential=potential.cpu().numpy(),
                          clean=clean.cpu().numpy(), responses=response,
                          interaction_pair=np.array([first_id, second_id]),
                          interaction_score=np.array(float(synergy[top].abs().mean())),
                          split=np.array(e['split']))
        temp = target.with_suffix('.partial')
        with temp.open('wb') as file:
            np.savez_compressed(file, **result)
        temp.replace(target)
        print('FEATURE_PROBE', i + 1, len(rows), e['split'], e['token'], flush=True)


def load_probes(split):
    rows = [e for e in ROWS if e['split'] == split and
            (OUT / 'probes' / f"{e['token']}.npz").exists()]
    if not rows:
        raise RuntimeError(f'No {split} probes')
    x, y, benefit = [], [], []
    for e in rows:
        with np.load(OUT / 'probes' / f"{e['token']}.npz") as z:
            x.append(z['features'])
            importance = z['potential'].copy()
            top = np.sort(z['clean'])[-8:]
            synergy = float(z['interaction_score']) / max(float(top.std()), 1e-5)
            for flat_index in z['interaction_pair']:
                np.add.at(importance.reshape(-1), int(flat_index), .5 * synergy)
            y.append(importance)
            oracle = np.load(OLD / 'metrics' / f"{e['token']}_oracle.npz")
            bank = np.load(OLD / 'candidate_bank' / f"{e['token']}.npz")
            keep = np.flatnonzero(np.isfinite(oracle['oracle']))
            truth = oracle['oracle'][keep]
            source = bank['sources'][keep]
            quality = (np.prod(oracle['components'][keep, :4], axis=1) == 1) & \
                      ~np.isin(source, ['native', 'gtrs_native_top64'])
            native = np.isin(source, ['native', 'gtrs_native_top64'])
            baseline = z['clean'][keep]
            base_quality = pair_accuracy(baseline[quality], truth[quality])
            base_native = pair_accuracy(baseline[native], truth[native])
            gains = np.zeros((4, *GRID), np.float32)
            for region in range(4 * GRID[0] * GRID[1]):
                sharp = z['responses'][region, 1, keep]
                blur = z['responses'][region, 0, keep]
                def delta(pred):
                    q = pair_accuracy(pred[quality], truth[quality]) - base_quality
                    n = pair_accuracy(pred[native], truth[native]) - base_native
                    if not np.isfinite(q): q = 0.
                    if not np.isfinite(n): n = 0.
                    return q - .5 * max(0, -n)
                gains.reshape(-1)[region] = np.clip(.5 + 8 * (delta(sharp) - .5 * delta(blur)), 0, 1)
            benefit.append(gains)
    return (rows, torch.tensor(np.stack(x), device='cuda'),
            torch.tensor(np.stack(y), device='cuda'),
            torch.tensor(np.stack(benefit), device='cuda'))


def train(steps):
    torch.manual_seed(71)
    torch.set_num_threads(4)
    train_rows, x, y, benefit = load_probes('train')
    val_rows, vx, vy, val_benefit = load_probes('val')
    model = Refiner().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    # Rank within a camera. Absolute scale differs across scenes.
    target = y / y.flatten(1).amax(1).clamp_min(1e-6)[:, None, None, None]
    val_target = vy / vy.flatten(1).amax(1).clamp_min(1e-6)[:, None, None, None]
    best = float('inf')
    history = []
    for step in range(steps):
        model.train()
        ids = torch.randint(len(x), (min(8, len(x)),), device='cuda')
        prediction = model(x[ids])
        loss = F.mse_loss(torch.sigmoid(prediction[:, 0]), target[ids])
        loss += .5 * F.mse_loss(torch.sigmoid(prediction[:, 1]), benefit[ids])
        # Adjacent locations interact through the 3x3 conv receptive field.
        loss += .2 * F.mse_loss(F.softmax(prediction[:, 0].flatten(1), -1),
                               F.softmax(4 * target[ids].flatten(1), -1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                val_prediction = torch.sigmoid(model(vx))
                v = float(F.mse_loss(val_prediction[:, 0], val_target) +
                          .5 * F.mse_loss(val_prediction[:, 1], val_benefit))
            history.append(dict(step=step, train_loss=float(loss.detach()), val_loss=v))
            if v < best:
                best = v
                torch.save(dict(state=model.state_dict(), step=step, train_tokens=[r['token'] for r in train_rows],
                                val_tokens=[r['token'] for r in val_rows], grid=GRID),
                           OUT / 'refiner.pt')
            print('FEATURE_REFINER_TRAIN', step, v, flush=True)
    dump(OUT / 'training.json', dict(parameters=sum(p.numel() for p in model.parameters()),
         train_scenes=len(train_rows), val_scenes=len(val_rows), history=history,
         selected_val_loss=best, input='RGB/contrast/sharpness + camera one-hot + layer9 region representation',
         supervision='blur/sharpen score margin change, neighboring-pair interaction and train-only oracle ranking benefit'))


def evaluate(rows):
    torch.set_num_threads(4)
    refiner = Refiner().cuda().eval()
    saved = torch.load(OUT / 'refiner.pt', map_location='cuda', weights_only=True)
    checkpoint_sha256 = hashlib.sha256((OUT / 'refiner.pt').read_bytes()).hexdigest()
    refiner.load_state_dict(saved['state'])
    model = load_model().eval().requires_grad_(False)
    output = OUT / 'evaluation'
    output.mkdir(exist_ok=True)
    records = []
    for i, e in enumerate(rows):
        target = output / f"{e['token']}.npz"
        reusable = False
        if target.exists():
            with np.load(target) as prior:
                reusable = 'checkpoint_sha256' in prior.files and str(prior['checkpoint_sha256']) == checkpoint_sha256
        if reusable:
            with np.load(target) as z:
                variants = {name: z[name] for name in ['clean', 'learned', 'uniform', 'random']}
        else:
            bank, image, trajectories, ego = scene_inputs(e)
            rgb, blurred = rgb_and_blur(image)
            with torch.inference_mode():
                clean, representation = clean_with_representation(model, image, trajectories, ego)
                logits = refiner(descriptors(rgb, blurred, representation))
                gates = torch.sigmoid(logits[:, 0]) * torch.sigmoid(logits[:, 1])
                flat = gates.flatten(1)
                k = max(1, round(flat.shape[1] * .25))
                mask = torch.zeros_like(flat).scatter_(1, flat.argsort(dim=1, descending=True)[:, :k], 1).reshape(4, *GRID)
                random = torch.zeros_like(flat).scatter_(1, torch.rand(flat.shape, device='cuda',
                            generator=torch.Generator(device='cuda').manual_seed(17)).argsort(dim=1)[:, :k], 1).reshape(4, *GRID)
                variants = dict(clean=clean.cpu().numpy(),
                                learned=score(model, edited_image(rgb, blurred, mask),
                                              trajectories, ego).cpu().numpy(),
                                uniform=score(model, edited_image(rgb, blurred, torch.ones_like(mask)),
                                              trajectories, ego).cpu().numpy(),
                                random=score(model, edited_image(rgb, blurred, random),
                                             trajectories, ego).cpu().numpy())
            assert np.max(abs(variants['clean'] - bank['baseline'])) < 2e-4
            temp = target.with_suffix('.partial')
            with temp.open('wb') as file:
                np.savez_compressed(file, **variants, checkpoint_sha256=np.array(checkpoint_sha256),
                                    mask=mask.cpu().numpy(),
                                    predicted_importance=logits.cpu().numpy())
            temp.replace(target)
        bank = np.load(OLD / 'candidate_bank' / f"{e['token']}.npz")
        oracle = np.load(OLD / 'metrics' / f"{e['token']}_oracle.npz")
        keep = np.flatnonzero(np.isfinite(oracle['oracle']))
        y = oracle['oracle'][keep]
        source = bank['sources'][keep]
        ooc = ~np.isin(source, ['native', 'gtrs_native_top64'])
        valid = np.prod(oracle['components'][keep, :4], axis=1) == 1
        for name, scores in variants.items():
            s = scores[keep]
            chosen = int(s.argmax())
            records.append(dict(token=e['token'], log=e['log'], split=e['split'], method=name,
                                quality=pair_accuracy(s[ooc & valid], y[ooc & valid]),
                                ooc=pair_accuracy(s[ooc], y[ooc]),
                                native=pair_accuracy(s[~ooc], y[~ooc]),
                                regret=float(y.max() - y[chosen]),
                                zero=float(not valid[chosen])))
        print('FEATURE_REFINER_EVAL', i + 1, len(rows), e['split'], e['token'], flush=True)
    summary = {}
    for split in sorted({r['split'] for r in records}):
        for method in ['clean', 'learned', 'uniform', 'random']:
            take = [r for r in records if r['split'] == split and r['method'] == method]
            if take:
                summary[f'{split}/{method}'] = {key: float(np.nanmean([r[key] for r in take]))
                    for key in ['quality', 'ooc', 'native', 'regret', 'zero']}
    dump(OUT / 'results.json', dict(summary=summary, per_scene=records,
         scope='Fixed candidate bank and canonical raw single-stage PDMS; old development splits; no new CEM or fresh-log claim.'))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['probe', 'train', 'evaluate'])
    parser.add_argument('--train-count', type=int, default=12)
    parser.add_argument('--val-count', type=int, default=4)
    parser.add_argument('--test-count', type=int, default=0)
    parser.add_argument('--steps', type=int, default=200)
    args = parser.parse_args()
    if args.stage == 'probe':
        rows = [e for e in ROWS if e['split'] == 'train'][:args.train_count]
        rows += [e for e in ROWS if e['split'] == 'val'][:args.val_count]
        probe(rows)
    elif args.stage == 'train':
        train(args.steps)
    else:
        rows = [e for e in ROWS if e['split'] == 'val'][:args.val_count]
        rows += [e for e in ROWS if e['split'] == 'test'][:args.test_count]
        evaluate(rows)
