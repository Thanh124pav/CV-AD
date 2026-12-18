import json,lzma,pickle,time,concurrent.futures
import numpy as np
from oracle_navsim_official_raw_pdms import R,P,evaluate

def process(path):
 target=path.with_name(path.stem+'_oracle.npz')
 if target.exists():return path.stem
 try:
  with np.load(path) as b:trajs=np.stack([b['anchor'],b['trajectory'],b['cem_mean']])
 except (ValueError,EOFError,OSError):return None
 token=path.name.split('_')[0];cache=pickle.load(lzma.open(json.loads((R/'v2_cache_paths'/f'{token}.json').read_text())['metric_cache'],'rb'))
 out=evaluate(cache,trajs,check=True);np.savez_compressed(target,**out);return path.stem
if __name__=='__main__':
 root=R/'downstream';root.mkdir(exist_ok=True)
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  while True:
   paths=[p for p in root.glob('*.npz') if not p.name.endswith('_oracle.npz') and not p.with_name(p.stem+'_oracle.npz').exists()]
   for name in pool.map(process,paths):
    if name:print('DOWNSTREAM ORACLE',name,flush=True)
   if (R/'STOP_DOWNSTREAM_ORACLES').exists() and not paths:break
   time.sleep(10)
