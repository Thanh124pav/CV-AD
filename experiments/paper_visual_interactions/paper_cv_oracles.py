"""Official raw single-stage PDMS labels; test opening gated by frozen predictions."""
from common import *
OUT=R/'paper_visual_interactions_20261211'
from oracle_navsim_official_raw_pdms import Scene,SensorConfig,NavSimScenario,MetricCacheProcessor,S,evaluate
import pickle,concurrent.futures,hashlib,argparse

def process_log(arg):
 log,rows=arg;frames=pickle.load(open(P/'data/logs'/f'{log}.pkl','rb'));processor=MetricCacheProcessor(str(OUT/'metric_cache'),False,S)
 for e in rows:
  target=OUT/'oracle'/e['split']/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(OUT/'banks'/f"{e['token']}.npz");i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],P/'data/sensor_blobs',4,10,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],'nuplan-maps-v1.0');cache=processor.compute_metric_cache(scenario);cache.file_path.parent.mkdir(exist_ok=True,parents=True);cache.dump();result=evaluate(cache,b['trajectories'],check=True);result['metric_cache_path']=np.array(str(cache.file_path));target.parent.mkdir(exist_ok=True,parents=True)
  with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**result)
  target.with_suffix('.partial').replace(target);print('PAPER_ORACLE',e['split'],e['token'],len(result['oracle']),flush=True)

def main(split):
 while not (OUT/'data/manifest.json').exists():time.sleep(5)
 if split=='test':
  while not (OUT/'TEST_PREDICTIONS_DONE.json').exists():time.sleep(5)
  assert (OUT/'selection.json').exists();files=sorted((OUT/'predictions/test').glob('*.npz'));m=json.loads((OUT/'data/manifest.json').read_text());assert len(files)==sum(e['split']=='test' for e in m['scenes']);dump(OUT/'TEST_OUTCOME_OPENING.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),prediction_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},selection_sha256=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),manifest_sha256=hashlib.sha256((OUT/'data/manifest.json').read_bytes()).hexdigest(),precommit_sha256=hashlib.sha256((OUT/'PRECOMMIT.json').read_bytes()).hexdigest()))
 rows=[e for e in json.loads((OUT/'data/manifest.json').read_text())['scenes'] if (e['split']=='test')==(split=='test')]
 while True:
  ready=[e for e in rows if (OUT/'banks'/f"{e['token']}.npz").exists() and not (OUT/'oracle'/e['split']/f"{e['token']}.npz").exists()]
  groups={}
  for e in ready:groups.setdefault(e['log'],[]).append(e)
  if groups:
   with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(process_log,groups.items()))
  if all((OUT/'oracle'/e['split']/f"{e['token']}.npz").exists() for e in rows):dump(OUT/f'ORACLE_{split.upper()}_DONE.json',dict(scenes=len(rows)));return
  time.sleep(10)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['trainval','test'],required=True);main(p.parse_args().split)
