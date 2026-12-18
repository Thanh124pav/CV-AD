"""Independent official canonical labels; withheld from all fitting/selection."""
from common import *
import pickle,concurrent.futures
from oracle_navsim_official_raw_pdms import Scene,SensorConfig,NavSimScenario,MetricCacheProcessor,S,evaluate
FRESH=R/os.environ.get('CV_FRESH_NAME','fresh');FD=FRESH/'data'
def process(log):
 rows=json.loads((FD/'manifest.json').read_text())['scenes'];indices=json.loads((FRESH/'labelled_indices.json').read_text());frames=pickle.load(open(FD/'logs'/f'{log}.pkl','rb'));processor=MetricCacheProcessor(str(FRESH/'metric_cache'),False,S);folder=FRESH/'oracle';folder.mkdir(exist_ok=True)
 for e in [e for e in rows if e['log']==log]:
  token=e['token'];target=folder/f'{token}.npz'
  if target.exists():continue
  i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],FD/'sensor_blobs',4,10,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],'nuplan-maps-v1.0');cache=processor.compute_metric_cache(scenario);cache.file_path.parent.mkdir(parents=True,exist_ok=True);cache.dump();b=np.load(FRESH/'candidate_bank'/f'{token}.npz');take=np.array(indices[token]);result=evaluate(cache,b['trajectories40'][take],check=True);result['labelled_indices']=take;np.savez_compressed(target,**result);print('FRESH_CANONICAL_ORACLE',token,len(take),flush=True)
if __name__=='__main__':
 m=json.loads((FD/'manifest.json').read_text())
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(process,m['logs']))
 dump(FRESH/'oracle_complete.json',dict(scenes=len(m['scenes']),purpose='Withheld until final validation-only configuration selection'))
