import json,time,copy
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from ranking import new_acc_fast
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
class TokenHead(nn.Module):
 def __init__(self):
  super().__init__();self.norm=nn.LayerNorm(256);self.net=nn.Sequential(nn.Linear(256+35,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,9))
 def forward(self,x,tr,ego):
  eg=ego/ego.new_tensor([10,10,3.14,15,15,4,4,1,1,1,1]);tau=tr.flatten(-2)/tr.new_tensor([30,10,3.14159]*8)
  return self.net(torch.cat([self.norm(x),tau,eg.expand(len(x),-1)],-1))
def read(depth):
 rows=[]
 for e in json.loads((P/'data/manifest.json').read_text())['scenes']:
  if e['split']=='test': continue
  token=e['token']
  with np.load(R/'cross_bank'/f'{token}_drivor_depth.npz') as f,np.load(R/'cross_bank'/f'{token}_oracle.npz') as o,np.load(R/'cross_bank'/f'{token}_gtrs.npz') as b,np.load(R/'candidate_bank'/f'{token}.npz') as orig:
   keep=np.isfinite(o['oracle'])
   source=np.where(b['sources']=='native','native','new')[keep]
   rows.append(dict(**e,x=torch.from_numpy(f[f'features_{depth}'][keep]).float().cuda(),tr=torch.from_numpy(b['trajectories40'][keep,4::5]).float().cuda(),ego=torch.from_numpy(orig['ego'][-1]).float().cuda(),y=torch.from_numpy(o['oracle'][keep]).float().cuda(),comp=torch.from_numpy(o['components'][keep]).float().cuda(),sources=source,original=orig['baseline'][keep]))
 return rows
@torch.no_grad()
def valid(model,rows):
 a=[];reg=[]
 for e in rows:
  pred=model(e['x'],e['tr'],e['ego'])[:,-1].cpu().numpy();y=e['y'].cpu().numpy();a.append(new_acc_fast(pred,y,e['sources']));reg.append(y.max()-y[pred.argmax()])
 return float(np.nanmean(a)),float(np.mean(reg))
def train(depth,setting,seed):
 name=f'drivor_decoder_d{depth}_{setting}_s{seed}';path=R/'checkpoints'/f'{name}.pt'
 if path.exists():return
 rows=read(depth);tr=[e for e in rows if e['split']=='train'];va=[e for e in rows if e['split']=='val']
 torch.manual_seed(seed);rng=np.random.default_rng(seed);model=TokenHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
 best=-np.inf;state=None;bestepoch=0;hist=[]
 for epoch in range(80):
  model.train()
  for start in range(0,len(tr),8):
   opt.zero_grad();loss=0
   for index in rng.permutation(len(tr))[:8]:
    e=tr[index];eligible=np.where(e['sources']=='native')[0] if setting=='native' else np.arange(len(e['sources']));ids=torch.as_tensor(rng.choice(eligible,min(128,len(eligible)),replace=False),device='cuda')
    logits=model(e['x'][ids],e['tr'][ids],e['ego']);y=e['y'][ids];ii=torch.randint(len(ids),(2048,),device='cuda');jj=torch.randint(len(ids),(2048,),device='cuda');dy=y[ii]-y[jj];ok=dy.abs()>.02
    rank=F.softplus(-(logits[ii,-1]-logits[jj,-1])*dy.sign())[ok].mean() if ok.any() else logits.sum()*0
    loss=loss+rank+F.binary_cross_entropy_with_logits(logits[:,-1],y)+.5*F.binary_cross_entropy_with_logits(logits[:,:8],e['comp'][ids])
   (loss/8).backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  model.eval();a,reg=valid(model,va);hist.append(dict(epoch=epoch,val_new_acc=a,val_regret=reg))
  if a>best+1e-5:best=a;state=copy.deepcopy(model.state_dict());bestepoch=epoch;bestreg=reg
  if epoch%10==0:print(name,epoch,round(a,4),round(reg,4),'best',bestepoch,flush=True)
  if epoch-bestepoch>=15:break
 model.load_state_dict(state)
 with torch.no_grad():pr=np.concatenate([model(e['x'],e['tr'],e['ego'])[:,-1].cpu().numpy() for e in tr]);original=np.concatenate([e['original'] for e in tr])
 scale=float(np.std(original)/max(np.std(pr),1e-6));offset=float(np.mean(original)-scale*np.mean(pr))
 cfg=dict(name=name,depth=depth,setting=setting,seed=seed,best_epoch=bestepoch,val_new_acc=best,val_regret=bestreg,scale=scale,offset=offset,history=hist,params=sum(p.numel() for p in model.parameters()),scope='DrivoR scorer decoder prefixes as matched functional-stage control to GTRS; frozen original native generator')
 torch.save(dict(state_dict=state,config=cfg),path);(R/'configs'/f'{name}.json').write_text(json.dumps(cfg,indent=2));print('TRAINED',name,best,flush=True)
if __name__=='__main__':
 while len(list((R/'cross_bank').glob('*_drivor_depth.npz')))<157 or not all((R/'metrics'/f"{e['token']}_oracle.npz").exists() for e in json.loads((P/'data/manifest.json').read_text())['scenes'] if e['split']!='test'):print('WAIT GTRS taps',len(list((R/'cross_bank').glob('*_drivor_depth.npz'))),flush=True);time.sleep(15)
 selections={}
 for setting in ['expanded']:
  for seed in [2,3,5]:
   for d in [4,1,2,3]:train(d,setting,seed)
   cs=[json.loads((R/'configs'/f'drivor_decoder_d{d}_{setting}_s{seed}.json').read_text()) for d in [1,2,3]]
   selections[f'{setting}_s{seed}']=max(cs,key=lambda c:(c['val_new_acc'],-c['val_regret']))['name']
 (R/'configs/selected_drivor_decoder_depths.json').write_text(json.dumps(selections,indent=2))
