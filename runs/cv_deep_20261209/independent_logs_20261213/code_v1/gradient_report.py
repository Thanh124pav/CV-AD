from common import *
from collections import defaultdict
G=R/'intensity_gradient';oracle_cache={}
for e in ROWS:
 b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.isfinite(o['oracle']);oracle_cache[e['token']]=(o['oracle'][keep],np.prod(o['components'][keep,:4],axis=1)==1,~np.isin(b['sources'][keep],['native','gtrs_native_top64']))
groups=defaultdict(list);joint=defaultdict(list)
for path in (G/'metrics').glob('*.json'):
 z=json.loads(path.read_text())
 if z.get('phase')!='verified':continue
 if '_probe_' in z['name']:groups[(z['phase'],z['mode'])].append(z)
 elif '_joint_' in z['name']:
  scores=np.load(G/'predictions'/f"{z['name']}.npz")['score']
  for i,r in enumerate(z['per_scene']):
   y,v,new=oracle_cache[r['token']];r['quality_ooc']=pair_accuracy(scores[i][v&new],y[v&new])
  joint[(z['phase'],z['mode'])].append(z)
result={'forecast':{},'ranking':{},'paired':{}};lines=['# Intensity-gradient hypothesis: controlled experiments','Future camera frames are ground truth only. All inputs are current/history features, ego state and supplied planned trajectory. Signed It is a finite difference at fixed camera pixels; Ix/Iy are signed Sobel derivatives. These are image changes, not absolute world velocities.','626 real logged trajectory windows, overlapping within logs only; train/val/test separate logs. A window has only its real executed trajectory as camera ground truth. Alternate candidates do not have branch-camera ground truth.','Pilot masks missing future frames. Full phase refreshes the same precommitted windows after acquisition. Best checkpoint selected on old validation only; old test is exploratory.','', '## Forecast heads', 'Phase / mode | seeds | temporal RMSE | zero-change baseline RMSE | temporal active sign accuracy | spatial Ix RMSE | spatial Iy RMSE','---|---:|---:|---:|---:|---:|---:']
for (phase,mode),zs in sorted(groups.items()):
 def mean(channel,metric):return float(np.mean([z['forecast']['test'][channel][metric] for z in zs]))
 values=dict(seeds=len(zs),It_RMSE=mean('It','rmse'),It_persistence_RMSE=mean('It','persistence_rmse'),It_sign_accuracy=mean('It','active_sign_accuracy'),Ix_RMSE=mean('Ix','rmse'),Iy_RMSE=mean('Iy','rmse'));result['forecast'][phase+'_'+mode]=values;lines.append(f"{phase}/{mode} | {len(zs)} | {values['It_RMSE']:.5f} | {values['It_persistence_RMSE']:.5f} | {values['It_sign_accuracy']:.3f} | {values['Ix_RMSE']:.5f} | {values['Iy_RMSE']:.5f}")
lines+=['','## Ranking auxiliary supervision','Phase / mode | seeds | test common OOC accuracy % | test top1 regret | validation regret | valid-only OOC accuracy %','---|---:|---:|---:|---:|---:']
for (phase,mode),zs in sorted(joint.items()):
 def average(split,metric):return float(np.nanmean([r[metric] for z in zs for r in z['per_scene'] if r['split']==split]))
 vals=dict(seeds=len(zs),test_ooc=average('test','ooc'),test_quality_ooc=average('test','quality_ooc'),test_regret=average('test','regret'),val_regret=average('val','regret'));result['ranking'][phase+'_'+mode]=vals;lines.append(f"{phase}/{mode} | {len(zs)} | {100*vals['test_ooc']:.2f} | {vals['test_regret']:.4f} | {vals['val_regret']:.4f} | {100*vals['test_quality_ooc']:.2f}")
for (phase,mode),zs in joint.items():
 basemode='history_none' if mode=='history_both' else 'none';base={z['seed']:z for z in joint.get((phase,basemode),[])};paired=[]
 for z in zs:
  if z['seed'] not in base:continue
  ref={r['token']:r for r in base[z['seed']]['per_scene'] if r['split']=='test'}
  for r in z['per_scene']:
   if r['token'] in ref:paired.append(dict(token=r['token'],log=r['log'],ooc=r['ooc']-ref[r['token']]['ooc'],regret=r['regret']-ref[r['token']]['regret'],quality_ooc=r['quality_ooc']-ref[r['token']]['quality_ooc']))
 if not paired:continue
 logs=sorted({r['log'] for r in paired});rng=np.random.default_rng(813);draws=rng.integers(len(logs),size=(4000,len(logs)));stats={}
 for metric in ['ooc','regret','quality_ooc']:
  # Average seeds per scene before bootstrapping independent log clusters.
  scene=defaultdict(list)
  for r in paired:
   if np.isfinite(r[metric]):scene[(r['log'],r['token'])].append(r[metric])
  per={k:float(np.mean(v)) for k,v in scene.items()};sums=np.array([sum(v for (l,t),v in per.items() if l==log) for log in logs]);ns=np.array([sum(l==log for l,t in per) for log in logs]);den=ns[draws].sum(1);boot=sums[draws].sum(1)[den>0]/den[den>0];stats[metric]=dict(mean=float(np.mean(list(per.values()))),ci95=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(per),logs=len(logs))
 result['paired'][phase+'_'+mode+'_vs_'+basemode]=stats
lines+=['','## Interpretation rules','- Forecasting alone tests accessibility of image-change information; it does not establish the cause of ranking error.','- Temporal auxiliary supervision must improve held-out ranking versus no auxiliary AND spatial-only/shuffled controls to support temporal supervision as the mechanism.','- History-none vs current-none isolates actual additional past visual evidence; history-both vs history-none isolates its auxiliary loss.','- No gradient truth is reused across alternate trajectories from the same start. All candidate forecasts without real branch images remain predictions.','- Three independent old-test logs give broad uncertainty; paired log-cluster bootstrap intervals are in metrics.json.','- Per-horizon derivative magnitude/sign metrics and exact masks are saved in individual model files and cache/.']
for phase in ['verified']:
 p=G/f'cache_{phase}.json'
 if p.exists():result[phase+'_coverage']=json.loads(p.read_text())['valid_all_channels_by_horizon'];lines+=['',f'{phase} coverage (complete 4-camera It/Ix/Iy per horizon):',json.dumps(result[phase+'_coverage'])]
dump(G/'metrics.json',result);(G/'REPORT.md').write_text('\n'.join(lines)+'\n');print('GRADIENT_REPORT',len(groups),len(joint),flush=True)
