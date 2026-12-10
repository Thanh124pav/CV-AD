import json,lzma,pickle,time,concurrent.futures
from pathlib import Path
import numpy as np
from oracles import R,evaluate_paths
# The official Trajectory class allows exact 40-pose 0.1s trajectories as well.
def process(path):
 token=path.name.removesuffix('_gtrs.npz');e=json.loads((R/'inputs'/f'{token}.json').read_text());cache=pickle.load(lzma.open(e['metric_cache'],'rb'))
 b=np.load(path);r=evaluate_paths(cache,b['trajectories40'],check=True)
 original=np.load(R/'metrics'/f'{token}_oracle.npz')['oracle']
 assert np.allclose(r['oracle'][:len(original)],original,atol=1e-5),'canonical interpolation changed original labels'
 np.savez_compressed(R/'cross_bank'/f'{token}_oracle.npz',**r)
 return token
if __name__=='__main__':
 paths=[p for p in (R/'cross_bank').glob('*_gtrs.npz') if not (R/'cross_bank'/p.name.replace('_gtrs','_oracle')).exists()]
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  for i,t in enumerate(pool.map(process,paths)):print('CROSS ORACLE',i+1,t,flush=True)
