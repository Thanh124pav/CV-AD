from common import *
from collections import defaultdict
G=R/'intensity_gradient';L=G/'lora';groups=defaultdict(list)
for path in L.glob('lora_gradient_*.json'):
 if path.stem.endswith('_progress'):continue
 z=json.loads(path.read_text());groups[z['config']['mode']].append(z)
lines=['# Vision-encoder LoRA gradient intervention','Same frozen candidate generator/bank; only LoRA image-encoder weights and matched readout train. Same warm ranking head and auxiliary-decoder initialization per seed. Future images are targets only; actual-current native65 context for logged-plan query. BF16 batch2, FP16 stored images, F32 readout; checkpoint selected on old validation regret.','Mode | seeds | steps | OOC accuracy % | valid-only OOC accuracy % | regret x100','---|---:|---:|---:|---:|---:'];summary={}
for mode,zs in sorted(groups.items()):
 vals={metric:float(np.nanmean([r[metric] for z in zs for r in z['per_scene'] if r['split']=='test'])) for metric in ['ooc','quality_ooc','regret']};vals.update(seeds=len(zs),steps=[z['steps_run'] for z in zs],truncated=[z['budget_truncated'] for z in zs]);summary[mode]=vals;lines.append(f"{mode} | {len(zs)} | {vals['steps']} | {100*vals['ooc']:.2f} | {100*vals['quality_ooc']:.2f} | {100*vals['regret']:.2f}")
dump(L/'summary.json',summary);(L/'REPORT.md').write_text('\n'.join(lines)+'\n');print('LORA_GRAD_REPORT_DONE',len(groups),flush=True)
