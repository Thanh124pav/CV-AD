import concurrent.futures,json,lzma,pickle,time
import numpy as np
from oracles import R,evaluate_paths
def process(path):
 token=path.name.removesuffix('_sparsedrive.npz');e=json.loads((R/'inputs'/f'{token}.json').read_text());c=pickle.load(lzma.open(e['metric_cache'],'rb'))
 with np.load(path) as b:r=evaluate_paths(c,b['trajectories'],check=True)
 np.savez_compressed(R/'cross_bank'/f'{token}_sparsedrive_oracle.npz',**r);return token
if __name__=='__main__':
 total=157
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  while True:
   paths=[p for p in (R/'cross_bank').glob('*_sparsedrive.npz') if not (R/'cross_bank'/p.name.replace('_sparsedrive','_sparsedrive_oracle')).exists()]
   if not paths:
    if len(list((R/'cross_bank').glob('*_sparsedrive_oracle.npz')))==total:break
    time.sleep(10);continue
   for i,t in enumerate(pool.map(process,paths)):print('SD ORACLE',t,flush=True)
