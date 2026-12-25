from common import *
from collections import defaultdict
G=R/'intensity_gradient';groups=defaultdict(list)
for path in (G/'metrics').glob('full_cv_rank_*.json'):
 z=json.loads(path.read_text());groups[z['mode']].append(z)
summary={};lines=['# Direct observed CV cue intervention','Only past/current images supply signed intensity derivatives and backward Farneback flow. No future camera input. Candidate-corridor pooling; every control retains the same coverage input. Same model, optimizer, ranking batches and supervision across modes. Validation-regret checkpoint selection. Old-test exploratory.','Mode | seeds | OOC accuracy % | valid-only OOC accuracy % | top1 regret','---|---:|---:|---:|---:']
for mode,zs in sorted(groups.items()):
 vals={m:float(np.nanmean([r[m] for z in zs for r in z['per_scene'] if r['split']=='test'])) for m in ['ooc','quality_ooc','regret']};vals['seeds']=len(zs);summary[mode]=vals;lines.append(f"{mode} | {len(zs)} | {100*vals['ooc']:.2f} | {100*vals['quality_ooc']:.2f} | {vals['regret']:.4f}")
paired={};base={z['seed']:z for z in groups.get('none',[])}
for mode,zs in groups.items():
 changes=defaultdict(list)
 for z in zs:
  if z['seed'] not in base:continue
  ref={r['token']:r for r in base[z['seed']]['per_scene'] if r['split']=='test'}
  for row in z['per_scene']:
   if row['token'] in ref:
    for metric in ['ooc','quality_ooc','regret']:
     if np.isfinite(row[metric]) and np.isfinite(ref[row['token']][metric]):changes[(metric,row['log'],row['token'])].append(row[metric]-ref[row['token']][metric])
 result={}
 for metric in ['ooc','quality_ooc','regret']:
  per={(l,t):np.mean(v) for (m,l,t),v in changes.items() if m==metric};logs=sorted({l for l,t in per});rng=np.random.default_rng(813);draws=rng.integers(len(logs),size=(4000,len(logs)));sums=np.array([sum(v for (l,t),v in per.items() if l==log) for log in logs]);counts=np.array([sum(l==log for l,t in per) for log in logs]);den=counts[draws].sum(1);boot=sums[draws].sum(1)[den>0]/den[den>0];result[metric]=dict(mean=float(np.mean(list(per.values()))),ci95=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(per),logs=len(logs))
 paired[mode+'_vs_none']=result
dump(G/'cv_rank_paired.json',paired)
dump(G/'cv_rank_metrics.json',summary);(G/'CV_RANK_REPORT.md').write_text('\n'.join(lines)+'\n');print('CV_RANK_REPORT_DONE',len(groups),flush=True)
