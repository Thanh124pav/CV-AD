"""Open new confirmation outcomes only after all trajectories are frozen."""
from common import *
from oracle_navsim_official_raw_pdms import Scene,SensorConfig,NavSimScenario,MetricCacheProcessor,S,evaluate
import pickle,lzma,concurrent.futures,hashlib
NEW=R/'late_confirm_20261211';CEM=NEW/'cem'

def process(log):
 m=json.loads((NEW/'data/manifest.json').read_text());processor=MetricCacheProcessor(str(NEW/'metric_cache'),False,S);frames=pickle.load(open(P/'data/logs'/f'{log}.pkl','rb'));methods=['anchor']+json.loads((CEM/'protocol.json').read_text())['methods']
 for e in [r for r in m['scenes'] if r['log']==log]:
  path=CEM/'confirmation'/f"{e['token']}.npz";target=path.with_name(path.stem+'_oracle.npz')
  if target.exists():continue
  i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],P/'data/sensor_blobs',4,10,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],'nuplan-maps-v1.0');cache=processor.compute_metric_cache(scenario);cache.file_path.parent.mkdir(parents=True,exist_ok=True);cache.dump();z=np.load(path);out=evaluate(cache,np.stack([z[name] for name in methods]),check=True);np.savez_compressed(target,methods=np.array(methods),**out);print('NEW_CONFIRM_ORACLE',e['token'],flush=True)

def run():
 assert (CEM/'TRAJECTORIES_DONE.json').exists();m=json.loads((NEW/'data/manifest.json').read_text());known={e['log'] for e in ROWS}
 for name in ['fresh','fresh_expanded']:known.update(json.loads((R/name/'data/manifest.json').read_text())['logs'])
 assert not known.intersection(m['logs']);assert len(m['logs'])==16
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (CEM/'confirmation').glob('*.npz') if not p.stem.endswith('_oracle')};assert len(hashes)==len(m['scenes']);dump(NEW/'OUTCOME_OPENING.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),prediction_sha256=hashes,protocol_sha256=hashlib.sha256((NEW/'PRECOMMIT.json').read_bytes()).hexdigest(),all_predictions_frozen=True,log_disjointness=True))
 with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(process,m['logs']))
 records=[]
 for e in m['scenes']:
  z=np.load(CEM/'confirmation'/f"{e['token']}_oracle.npz")
  for i,method in enumerate(z['methods']):records.append(dict(token=e['token'],log=e['log'],method=str(method),pdms=float(z['oracle'][i]),zero=float(np.prod(z['components'][i,:4])==0),DAC=float(z['components'][i,1])))
 methods=sorted({r['method'] for r in records});base={r['token']:r for r in records if r['method']=='original_toad'};summary={};paired={}
 for method in methods:
  rows=[r for r in records if r['method']==method];summary[method]=dict(n=len(rows),pdms=float(np.mean([r['pdms'] for r in rows])),zero=float(np.mean([r['zero'] for r in rows])));stats={};logs=sorted(m['logs']);draw=np.random.default_rng(813).integers(len(logs),size=(4000,len(logs)))
  for field in ['pdms','zero','DAC']:
   sums=np.array([sum(r[field]-base[r['token']][field] for r in rows if r['log']==log) for log in logs]);n=np.array([sum(r['log']==log for r in rows) for log in logs]);boot=sums[draw].sum(1)/n[draw].sum(1);stats[field]=dict(delta=float(np.mean([r[field]-base[r['token']][field] for r in rows])),ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(logs))
  paired[method]=stats
 primary=paired['hybrid_min_risk'];practical=primary['pdms']['delta']>=.005 and primary['zero']['delta']<=.005;supported=practical and primary['pdms']['ci95'][0]>0;dump(NEW/'RESULTS.json',dict(scenes=len(m['scenes']),logs=len(m['logs']),summary=summary,paired=paired,primary_method='hybrid_min_risk',primary_practical_gate=practical,primary_supported=supported,per_scene=records,scope='New log-disjoint confirmation; all trajectories frozen before oracle opening; no outcome-based fitting/selection. Raw single-stage PDMS.'))
 lines=['# New16log confirmation: frozen visual-value and risk-preserving methods',f'Scenes={len(m["scenes"])}, logs={len(m["logs"])}. Primary hybrid_min_risk. All predictions fixed before oracle opening; no tuning on this cohort. Raw single-stage PDMS, not EPDMS.','Method | PDMS x100 | Δ vs originalTOAD pp | log CI95% pp | zero %','---|---:|---:|---:|---:']
 for method,q in summary.items():
  d=paired[method]['pdms'];lines.append(f'{method} | {100*q["pdms"]:.3f} | {100*d["delta"]:+.3f} | [{100*d["ci95"][0]:+.3f}, {100*d["ci95"][1]:+.3f}] | {100*q["zero"]:.2f}')
 lines+=['',f'Primary practical gate: {practical}; supported (also CI lower>0): {supported}. Failure to meet the gate is not universal falsification.'];(NEW/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(NEW/'DONE.json',dict(scenes=len(m['scenes']),logs=len(m['logs'])));print('NEW_CONFIRM_REPORT_DONE',flush=True)
if __name__=='__main__':run()
