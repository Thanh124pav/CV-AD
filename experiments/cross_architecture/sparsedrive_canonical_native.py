import time,json,pickle,lzma,concurrent.futures
import numpy as np
from oracle_navsim_official_raw_pdms import P,R,OLD,evaluate
from ranking import rank_metrics

def process(e):
 token=e['token'];target=R/'metrics'/f'{token}_sparsedrive_native.npz'
 if target.exists():return None
 path=R/'v2_cache_paths'/f'{token}.json';cache=pickle.load(lzma.open(json.loads(path.read_text())['metric_cache'],'rb'))
 b=np.load(OLD/'cross_bank'/f'{token}_sparsedrive.npz');out=evaluate(cache,b['trajectories'],check=True)
 scores=b['scores'];out['native_scores']=scores;out['selected_oracle']=out['oracle'][scores.argmax()]
 assert np.max(abs(b['trajectories'][scores.argmax()]-b['selected']))<1e-5
 np.savez_compressed(target,**out)
 metric=rank_metrics(scores,out['oracle'],np.array(['native']*len(scores)))
 return dict(token=token,log=e['log'],split=e['split'],**metric)
if __name__=='__main__':
 rows=json.loads((P/'data/manifest.json').read_text())['scenes']
 while not all((R/'v2_cache_paths'/f"{e['token']}.json").exists() for e in rows):time.sleep(15)
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  result=[]
  for value in pool.map(process,rows):
   if value is not None:result.append(value);print('SD CANONICAL NATIVE',value['token'],flush=True)
 (R/'metrics/sparsedrive_native_per_scene.json').write_text(json.dumps(result,indent=2))
 print('SD CANONICAL NATIVE COMPLETE',flush=True)
