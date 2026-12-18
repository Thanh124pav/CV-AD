from common import *
import head_diagnosis as hd
original_load=hd.load
cache=None
def load(stage):
 global cache
 if cache is None:cache=original_load('drivor')
 d=int(stage.split('_')[-1]);data={k:v for k,v in cache.items() if k!='features'};features={dec:[] for dec in range(1,5)}
 for e in ROWS:
  z=np.load(R/'summary_path'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.isfinite(o['oracle'])
  for dec in features:features[dec].append(z[f'b{d}_decoder_{dec}'][keep])
 data['features']={dec:torch.tensor(np.stack(v),device='cuda',dtype=torch.float32) for dec,v in features.items()};return data
if __name__=='__main__':
 hd.load=load;configs=[]
 for seed in [2,3,5]:
  for width in [128,512]:
   for objective in ['pair','hardtop']:
    for d in [12,3,6,9]:
     for dec in [4,1,2,3]:configs.append(dict(name=f'summary_b{d}_dec{dec}_w{width}_{objective}_s{seed}',model=f'drivor_summary_{d}',depth=dec,width=width,objective=objective,seed=seed,epochs=160,patience=40))
 dump(R/'configs/summary_heads.json',configs);hd.run(configs)
