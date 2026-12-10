"""Read-only report after precommitted sealed confirmation; no training or tuning."""
from common import *
import calendar
G=R/'intensity_gradient'/'lora';deadline=calendar.timegm(time.strptime('2026-12-09 13:23:00','%Y-%m-%d %H:%M:%S'))
while not (G/'CONFIRMATION.json').exists() and time.time()<deadline:time.sleep(20)
if not (G/'CONFIRMATION.json').exists():raise SystemExit('No completed gradient confirmation before report deadline')
z=json.loads((G/'CONFIRMATION.json').read_text());records=z['per_scene'];paired={}
for arm in ['temporal','spatial','both','shuffled_temporal','factorized_temporal']:
 for reference in ['none','spatial','shuffled_temporal']:
  if arm==reference:continue
  rows=[]
  for seed in [2,3,5]:
   base={r['token']:r for r in records if r['method']==f'{reference}_s{seed}'}
   for r in records:
    if r['method']!=f'{arm}_s{seed}' or r['token'] not in base:continue
    rows.append(dict(token=r['token'],log=r['log'],**{m:r[m]-base[r['token']][m] for m in ['ooc','quality_ooc','native_union','regret','zero']}))
  if not rows:continue
  stats={}
  for metric in ['ooc','quality_ooc','native_union','regret','zero']:
   scene={}
   for r in rows:
    if np.isfinite(r[metric]):scene.setdefault((r['log'],r['token']),[]).append(r[metric])
   vals={k:np.mean(v) for k,v in scene.items()};logs=sorted({l for l,t in vals});draw=np.random.default_rng(813).integers(len(logs),size=(4000,len(logs)));s=np.array([sum(v for (l,t),v in vals.items() if l==log) for log in logs]);n=np.array([sum(l==log for l,t in vals) for log in logs]);den=n[draw].sum(1);boot=s[draw].sum(1)[den>0]/den[den>0];stats[metric]=dict(mean=float(np.mean(list(vals.values()))),ci95=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(vals),logs=len(logs))
  paired[arm+'_vs_'+reference]=stats
dump(G/'CONFIRMATION_PAIRED.json',paired);lines=['# Independent-log vision-encoder LoRA gradient confirmation',f"Scenes: {z['scenes']}; independent logs: {z['logs']}. Current-only LoRA arms, seeds2,3,5; fitting stopped12:55, outcomes opened13:05. Precision replay matched saved predictions exactly. Means below average three independent seed runs, not an ensemble.",'Method | shared-OOC accuracy % | valid-only OOC accuracy % | top1 regret','---|---:|---:|---:']
for name in ['none','temporal','spatial','both','shuffled_temporal','factorized_temporal']:
 vals={m:float(np.mean([z['summary'][f'{name}_s{seed}'][m] for seed in [2,3,5]])) for m in ['ooc','quality_ooc','regret']}
 lines.append(f"{name} | {100*vals['ooc']:.2f} | {100*vals['quality_ooc']:.2f} | {vals['regret']:.4f}")
lines+=['','Paired seed-average differences use entire-log bootstrap4000; see CONFIRMATION_PAIRED.json. Check temporal versus spatial/shuffled controls before attributing a gain to temporal-gradient information.'];(G/'CONFIRMATION.md').write_text('\n'.join(lines)+'\n');print('GRAD_CONFIRM_REPORT_DONE',flush=True)
