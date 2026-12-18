"""Matched frozen linear ridge probes: appearance and current object-center occupancy.
Not evidence of absolute information loss; all ridge selection on validation.
"""
import json,sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143'
rows=json.loads((P/'data/manifest.json').read_text())['scenes']
results={};per_scene=[]
for depth in [3,6,9,12]:
 data=[]
 for e in rows:
  with np.load(R/'candidate_bank'/f"{e['token']}.npz") as b,np.load(R/'metrics'/f"{e['token']}_visual.npz") as v:
   x=torch.from_numpy(b[f'patches_{depth}'].reshape(-1,384)).float().cuda()
   y=torch.from_numpy(np.concatenate([v['rgb_target'].reshape(-1,3),v['object_center_target'].reshape(-1,1)],-1)).float().cuda()
   data.append((e,x,y))
 train=[(x,y) for e,x,y in data if e['split']=='train']
 mean=torch.cat([x for x,y in train]).mean(0);std=torch.cat([x for x,y in train]).std(0).clamp_min(.01)
 def design(x):return torch.cat([(x-mean)/std,x.new_ones(len(x),1)],-1)
 cov=torch.zeros(385,385,device='cuda');cross=torch.zeros(385,4,device='cuda')
 for x,y in train:
  a=design(x);cov+=a.T@a;cross+=a.T@y
 choices=[]
 for alpha in [.1,1.,10.,100.]:
  penalty=torch.eye(385,device='cuda')*alpha;penalty[-1,-1]=0
  w=torch.linalg.solve(cov+penalty,cross)
  scores=[]
  for e,x,y in data:
   if e['split']=='val':scores.append(((design(x)@w[:,:3]-y[:,:3])**2).mean().item())
  choices.append((np.mean(scores),alpha,w))
 mse,alpha,w=min(choices,key=lambda v:v[0])
 torch.save({'mean':mean.cpu(),'std':std.cpu(),'weight':w.cpu(),'alpha':alpha,'val_rgb_mse':mse},R/'checkpoints'/f'probe_d{depth}.pt')
 result=dict(alpha=alpha,val_rgb_mse=mse)
 # All per-scene probe outcomes predeclared; no ranking hyperparameters use these test results.
 for e,x,y in data:
  pred=(design(x)@w).cpu().numpy();target=y.cpu().numpy()
  row=dict(token=e['token'],split=e['split'],log=e['log'],depth=depth,rgb_mse=float(((pred[:,:3]-target[:,:3])**2).mean()))
  if np.unique(target[:,3]).size>1:
   row['occupancy_auc']=float(roc_auc_score(target[:,3],pred[:,3]));row['occupancy_ap']=float(average_precision_score(target[:,3],pred[:,3]))
  per_scene.append(row)
 results[depth]=result;print('PROBE',depth,result,flush=True)
 del data,train
 torch.cuda.empty_cache()
(R/'metrics/probes.json').write_text(json.dumps({'selection':results,'per_scene':per_scene},indent=2))
