"""Matched CEM optimizer-seed robustness, old cohorts only; no retuning."""
from common import *
import subprocess
OUT=R/'late_layer_followup_20261211';dump(OUT/'MULTISEED_PROTOCOL.json',dict(seeds=[2,3,5],methods=['original_toad','hybrid_original_risk','hybrid_min_risk'],scope='Old29val/103prior scenes, matched seed per method. Seed2 already observed;3/5 additional robustness, not new log confirmation. No retuning or changes to new16log primary seed2.'))
procs=[];logs=[]
for seed in [3,5]:
 env=dict(os.environ,CV_CEM_SEED=str(seed));cmd=['srun','--jobid=69879','--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=3','bash','-c','cd /mnt/data/thanhpv/CV-AD && source scripts/env.sh && export CV_CEM_SEED='+str(seed)+' && "$PY" -u experiments/late_layer_interventions/late_layer_followup_cem_hybrid.py']
 with (OUT/f'multiseed_s{seed}_gpu.log').open('a') as log:subprocess.run(cmd,cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 log=(OUT/f'multiseed_s{seed}_oracles.log').open('a');logs.append(log);procs.append(subprocess.Popen([sys.executable,'-u','experiments/late_layer_interventions/late_layer_followup_cem_hybrid_oracles.py'],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT))
for p in procs:assert p.wait()==0
for log in logs:log.close()
allrecords=[]
for seed in [2,3,5]:
 folder=OUT/('cem_risk_hybrid' if seed==2 else f'cem_risk_hybrid_s{seed}');z=json.loads((folder/'RESULTS.json').read_text());allrecords += [dict(r,seed=seed) for r in z['per_scene']]
summary={};paired={}
for split in ['val','replication']:
 for method in ['original_toad','hybrid_original_risk','hybrid_min_risk']:
  rows=[r for r in allrecords if r['split']==split and r['method']==method];summary[split+'/'+method]=dict(pdms=float(np.mean([r['pdms'] for r in rows])),zero=float(np.mean([r['zero'] for r in rows])),seeds=[2,3,5],scenes=len(rows)//3)
  base={(r['token'],r['seed']):r for r in allrecords if r['split']==split and r['method']=='original_toad'};by={};logs={}
  for r in rows:by.setdefault(r['token'],[]).append(r['pdms']-base[(r['token'],r['seed'])]['pdms']);logs[r['token']]=r['log']
  vals={token:float(np.mean(v)) for token,v in by.items()};names=sorted(set(logs.values()));s=np.array([sum(v for token,v in vals.items() if logs[token]==l) for l in names]);n=np.array([sum(logs[token]==l for token in vals) for l in names]);draw=np.random.default_rng(813).integers(len(names),size=(4000,len(names)));boot=s[draw].sum(1)/n[draw].sum(1);paired[split+'/'+method]=dict(delta=float(np.mean(list(vals.values()))),ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(names))
dump(OUT/'MULTISEED_RESULTS.json',dict(summary=summary,paired=paired,per_scene=allrecords,scope='Average3fixed optimizer seeds within each scene, then bootstrap whole logs. Not3independent datasets.'))
lines=['# CEM robustness across optimizer seeds2/3/5','Old cohorts reused; no new method selection. Seeds matched across methods; average within scene then log bootstrap.','Method | split | PDMS x100 | Δ pp | CI95% pp','---|---|---:|---:|---:']
for key,v in summary.items():
 split,method=key.split('/',1);p=paired[key];lines.append(f'{method} | {split} | {100*v["pdms"]:.3f} | {100*p["delta"]:+.3f} | [{100*p["ci95"][0]:+.3f}, {100*p["ci95"][1]:+.3f}]')
(OUT/'MULTISEED.md').write_text('\n'.join(lines)+'\n');print('MULTISEED_REPORT_DONE',flush=True)
