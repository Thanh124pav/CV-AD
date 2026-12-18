"""Canonical official single-stage PDMS labels for new selected CEM trajectories."""
from common import *
from oracle_navsim_official_raw_pdms import evaluate
import lzma,pickle,concurrent.futures
OUT=R/'late_layer_followup_20261211';CEM_SEED=int(os.environ.get('CV_CEM_SEED','2'));CEM=OUT/('cem_risk_hybrid' if CEM_SEED==2 else f'cem_risk_hybrid_s{CEM_SEED}')

def process(task):
 root,e=task;path=CEM/e['split']/f"{e['token']}.npz";target=path.with_name(path.stem+'_oracle.npz')
 if target.exists():return
 if not path.exists():return
 protocol=json.loads((CEM/'protocol.json').read_text());methods=['anchor']+protocol['methods'];p=np.load(path)
 cachepath=Path(json.loads((OLD/'v2_cache_paths'/f"{e['token']}.json").read_text())['metric_cache']) if root is None else root/'metric_cache'/e['log']/'unknown'/e['token']/'metric_cache.pkl'
 cache=pickle.load(lzma.open(cachepath,'rb'));out=evaluate(cache,np.stack([p[m] for m in methods]),check=True);np.savez_compressed(target,methods=np.array(methods),**out);print('FOLLOWUP_CEM_ORACLE',e['split'],e['token'],flush=True)

def run():
 entries=[(None,e) for e in ROWS if e['split']=='val']
 for root in [R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()]:entries += [(root,dict(e,split='replication')) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
 deadline=time.time()+3*3600
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
  while time.time()<deadline:
   todo=[(root,e) for root,e in entries if (CEM/e['split']/f"{e['token']}.npz").exists() and not (CEM/e['split']/f"{e['token']}_oracle.npz").exists()]
   list(pool.map(process,todo))
   if (CEM/'TRAJECTORIES_DONE.json').exists() and all((CEM/e['split']/f"{e['token']}_oracle.npz").exists() for root,e in entries):break
   time.sleep(5)
  else:raise RuntimeError('CEM oracle deadline exceeded; partial results retained')
 records=[]
 for root,e in entries:
  z=np.load(CEM/e['split']/f"{e['token']}_oracle.npz")
  for i,method in enumerate(z['methods']):records.append(dict(token=e['token'],log=e['log'],split=e['split'],method=str(method),pdms=float(z['oracle'][i]),zero=float(np.prod(z['components'][i,:4])==0)))
 summary={};paired={}
 for split in ['val','replication']:
  methods=sorted({r['method'] for r in records if r['split']==split});base={r['token']:r for r in records if r['split']==split and r['method']=='original_toad'}
  for method in methods:
   rows=[r for r in records if r['split']==split and r['method']==method];summary[split+'/'+method]=dict(n=len(rows),pdms=float(np.mean([r['pdms'] for r in rows])),zero=float(np.mean([r['zero'] for r in rows])));logs=sorted({r['log'] for r in rows});s=np.array([sum(r['pdms']-base[r['token']]['pdms'] for r in rows if r['log']==l) for l in logs]);n=np.array([sum(r['log']==l for r in rows) for l in logs]);draw=np.random.default_rng(813).integers(len(logs),size=(4000,len(logs)));boot=s[draw].sum(1)/n[draw].sum(1);paired[split+'/'+method]=dict(delta=float(np.mean([r['pdms']-base[r['token']]['pdms'] for r in rows])),ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(logs))
 dump(CEM/'RESULTS.json',dict(optimizer_seed=CEM_SEED,summary=summary,paired=paired,per_scene=records,scope='Prior cohorts reused; validation-selected V gain, no downstream tuning. Canonical raw single-stage PDMS, same CEM5x64elite8, seed recorded separately; native-mask and score-scale controls.'))
 lines=['# Downstream CEM: risk-preserving visual-quality intervention','Post-hoc mechanism experiment motivated by previous CEM tail failures. Same29val/103prior scenes reused, NOT independent confirmation; no per-scene oracle-based guard or fitting. Same native generator, seed, CEM5x64elite8. Raw single-stage PDMS, not EPDMS.','Method | split | N | PDMS x100 | delta vs original TOAD pp | log CI95% pp','---|---|---:|---:|---:|---:']
 for key,v in summary.items():
  split,method=key.split('/',1);p=paired[key];lines.append(f'{method} | {split} | {v["n"]} | {100*v["pdms"]:.3f} | {100*p["delta"]:+.3f} | [{100*p["ci95"][0]:+.3f}, {100*p["ci95"][1]:+.3f}]')
 (CEM/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(CEM/'DONE.json',dict(scenes=len(entries)));print('FOLLOWUP_CEM_REPORT_DONE',flush=True)
if __name__=='__main__':run()
