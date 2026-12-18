"""Summarize the new refiner pilot with paired scene and log uncertainty."""
from common import *

OUT = R / 'decision_feature_refiner_v2_20261211'
results = json.loads((OUT / 'results.json').read_text())
training = json.loads((OUT / 'training.json').read_text())
rows = results['per_scene']
metrics = ['quality', 'ooc', 'native', 'regret', 'zero']
paired = {}
for split in ['val', 'test']:
    for method in ['learned', 'uniform', 'random']:
        for reference in ['clean', 'random'] if method == 'learned' else ['clean']:
            a = {r['token']: r for r in rows if r['split'] == split and r['method'] == method}
            b = {r['token']: r for r in rows if r['split'] == split and r['method'] == reference}
            tokens = sorted(set(a) & set(b))
            logs = sorted({a[t]['log'] for t in tokens})
            if not tokens: continue
            output = {}
            for metric in metrics:
                differences = np.array([a[t][metric] - b[t][metric] for t in tokens], float)
                valid = np.isfinite(differences)
                used = [t for t, ok in zip(tokens, valid) if ok]
                groups = sorted({a[t]['log'] for t in used})
                if not groups:
                    output[metric] = dict(n=0, mean=None, log_ci95=None)
                    continue
                sums = np.array([sum(a[t][metric] - b[t][metric] for t in used if a[t]['log'] == group)
                                 for group in groups])
                counts = np.array([sum(a[t]['log'] == group for t in used) for group in groups])
                draw = np.random.default_rng(813).integers(len(groups), size=(4000, len(groups)))
                samples = sums[draw].sum(1) / counts[draw].sum(1)
                output[metric] = dict(n=len(used), logs=len(groups), mean=float(differences[valid].mean()),
                                      log_ci95=np.percentile(samples, [2.5, 97.5]).tolist())
            paired[f'{split}/{method}_vs_{reference}'] = output

changes = {}
for split in ['val', 'test']:
    selected = [r for r in rows if r['split'] == split and r['method'] == 'learned']
    common = [r for r in rows if r['split'] == split and r['method'] == 'clean']
    changed = 0
    for row in selected:
        with np.load(OUT / 'evaluation' / f"{row['token']}.npz") as z:
            token = row['token']
            ids = np.flatnonzero(np.isfinite(np.load(OLD / 'metrics' / f'{token}_oracle.npz')['oracle']))
            changed += int(z['learned'][ids].argmax() != z['clean'][ids].argmax())
    changes[split] = dict(scenes=len(selected),top1_changed=changed)

interactions = {}
for split in ['train', 'val']:
    values = []
    for e in ROWS:
        if e['split'] != split: continue
        path = OUT / 'probes' / f"{e['token']}.npz"
        if path.exists():
            with np.load(path) as z: values.append(float(z['interaction_score']))
    interactions[split] = dict(scenes=len(values), median_abs_score_synergy=float(np.median(values)))

dump(OUT / 'analysis.json', dict(paired=paired, changes=changes, interactions=interactions,
     note='Bootstrap resamples logs; test contains three logs and was previously analyzed in this repository.'))
lines = ['# Decision potential feature refiner: pilot result', '',
         'A 2×3 region grid per camera was probed with blur and unsharp masking on fixed 577 trajectory candidates. '
         'The target combines score-margin change, top-1 change and the non-additive response of a neighboring pair. '
         'A small CNN reads RGB statistics and layer-9 region features, predicts decision potential and train-only '
         'ranking benefit, then sharpens the highest-ranked 25% of regions per camera.', '',
         f"Training: {training['train_scenes']} train scenes; checkpoint chosen on {training['val_scenes']} validation scenes; "
         f"{training['parameters']} parameters. Frozen DrivoR and candidate bank.", '',
         '| Split | Method | Quality accuracy | OOC accuracy | Native accuracy | Regret (PDMS points) |',
         '|---|---|---:|---:|---:|---:|']
for split in ['val','test']:
    for method in ['clean','learned','uniform','random']:
        x = results['summary'][f'{split}/{method}']
        lines.append(f"| {split} | {method} | {100*x['quality']:.2f}% | {100*x['ooc']:.2f}% | "
                     f"{100*x['native']:.2f}% | {100*x['regret']:.2f} |")
lines += ['', 'Paired learned-minus-clean changes (log bootstrap, 95% CI):', '',
          '| Split | Quality pp | Native pp | Regret points | Top-1 changed |',
          '|---|---:|---:|---:|---:|']
for split in ['val','test']:
    p = paired[f'{split}/learned_vs_clean']
    def cell(metric):
        z = p[metric]
        return f"{100*z['mean']:+.2f} [{100*z['log_ci95'][0]:+.2f}, {100*z['log_ci95'][1]:+.2f}]"
    c = changes[split]
    lines.append(f"| {split} | {cell('quality')} | {cell('native')} | {cell('regret')} | "
                 f"{c['top1_changed']}/{c['scenes']} |")
lines += ['', 'Validation worsens quality and regret, and random masking is competitive on the old test. '
          'This pilot does not justify enabling the refiner in the driving policy. '
          'The old test has only three logs and has been examined in prior studies. '
          'These fixed-bank results do not measure CEM or closed-loop driving. '
          'Only one neighboring pair per scene was explicitly probed, so this is not a complete interaction map.', '',
          '## Reproduce on the experiment node', '',
          '```bash',
          'cd /mnt/data/thanhpv/CV-AD',
          'source scripts/env.sh',
          '"$PY" -u experiments/decision_refinement/decision_feature_refiner.py probe --train-count 89 --val-count 29',
          '"$PY" -u experiments/decision_refinement/decision_feature_refiner.py train --steps 300',
          '"$PY" -u experiments/decision_refinement/decision_feature_refiner.py evaluate --val-count 29 --test-count 39',
          '"$PY" -u experiments/decision_refinement/decision_feature_refiner_report.py',
          '```', '',
          'Raw probes, masks, predictions, checkpoint and paired numerical analysis are in this directory.']
(OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n')
print('FEATURE_REFINER_REPORT', OUT / 'REPORT.md', flush=True)
