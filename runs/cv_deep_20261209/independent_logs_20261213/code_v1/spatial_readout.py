"""Trajectory-conditioned spatial attention versus pooling and geometry bias.
Frozen image encoder; auxiliary supervision adapts readout, not backbone.
All inputs at inference: image features, calibration-derived corridor, ego, trajectory.
"""
from common import *
import argparse,copy
from torch import nn
import torch.nn.functional as F
from head_diagnosis import loss_fn,measure
from build_bank import corridor_weights
class Spatial(nn.Module):
 def __init__(self,width=128):
  super().__init__();self.norm=nn.LayerNorm(384);self.patch=nn.Linear(384,width);self.position=nn.Linear(6,width,bias=False);self.query=nn.Sequential(nn.Linear(35,width),nn.GELU(),nn.Linear(width,width));self.key=nn.Linear(width,width);self.value=nn.Linear(width,width);self.out=nn.Sequential(nn.Linear(width*2,width),nn.GELU(),nn.Linear(width,9));self.semantic=nn.Linear(width,9);self.match=nn.Linear(width,64);self.width=width
  pos=[]
  for c in range(4):
   for y in range(12):
    for x in range(21):pos.append([x/20,y/11,*np.eye(4)[c]])
  self.register_buffer('pos',torch.tensor(pos,dtype=torch.float32))
 def forward(self,patch,tr,ego,mode,corridor=None):
  b,n,_=tr.shape;v=self.patch(self.norm(patch));memory=v+self.position(self.pos)[None];q=self.query(torch.cat([tr,ego[:,None].expand(-1,n,-1)],-1))
  if mode=='global':context=self.value(v).mean(1)[:,None].expand(-1,n,-1)
  else:
   k=self.key(memory);val=self.value(v);qh=q.reshape(b,n,4,-1).transpose(1,2);kh=k.reshape(b,1008,4,-1).transpose(1,2);vh=val.reshape(b,1008,4,-1).transpose(1,2);bias=None
   if mode=='geometry':bias=torch.where(corridor>0,0.,-2.)[:,None]
   context=F.scaled_dot_product_attention(qh,kh,vh,attn_mask=bias).transpose(1,2).reshape(b,n,self.width)
  return self.out(torch.cat([context,q],-1)),v

def load():
 rows=[]
 for n,e in enumerate(ROWS):
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");z=np.load(R/'objects'/f"{e['token']}.npz");keep=np.where(np.isfinite(o['oracle']))[0];tr=b['trajectories'][keep];corridor=corridor_weights(torch.tensor(tr,device='cuda'),b['ks'],b['rts']).flatten(1)
  row=dict(**e,tr=torch.tensor(tr.reshape(-1,24)/np.tile([30,10,np.pi],8),dtype=torch.float32,device='cuda'),ego=torch.tensor(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],dtype=torch.float32,device='cuda'),y=torch.tensor(o['oracle'][keep],device='cuda',dtype=torch.float32),comp=torch.tensor(o['components'][keep],device='cuda',dtype=torch.float32),source=torch.tensor((b['sources'][keep]=='native').astype(float),device='cuda'),corridor=corridor)
  row['patch']={d:torch.tensor(b[f'patches_{d}'].reshape(1008,384),device='cuda') for d in [3,6,9,12]};rows.append(row)
  if n%40==0:print('SPATIAL_CACHE',n,flush=True)
 return rows

def run(configs):
 torch.set_num_threads(4);data=load();deadline=float(os.environ['CV_DEADLINE']);train=np.array([i for i,e in enumerate(ROWS) if e['split']=='train']);val=np.array([i for i,e in enumerate(ROWS) if e['split']=='val'])
 for c in configs:
  name=c['name'];target=R/'metrics'/f'{name}.json'
  if target.exists():continue
  if time.time()>deadline:break
  status('spatial_readout',config=name);torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);model=Spatial(c.get('width',128)).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);history=[];states={};best_a=-1;best_r=np.inf;bestepochs={};last=0;start=time.time()
  def forward(ids):
   b=[data[int(i)] for i in ids];p=torch.stack([d['patch'][c['depth']] for d in b]).float();tr=torch.stack([d['tr'] for d in b]);eg=torch.stack([d['ego'] for d in b]);co=torch.stack([d['corridor'] for d in b]);z,v=model(p,tr,eg,c['mode'],co);return z,b
  def evaluate(ids):
   scores=[]
   with torch.no_grad():
    for k in range(0,len(ids),8):scores.append(forward(ids[k:k+8])[0][...,-1])
   s=torch.cat(scores);b=[data[int(i)] for i in ids];return s,measure(s,torch.stack([d['y'] for d in b]),torch.stack([d['comp'] for d in b]),torch.stack([d['source'] for d in b]))
  for epoch in range(c['epochs']):
   model.train();perm=rng.permutation(train);losses=[]
   for k in range(0,len(perm),4):
    opt.zero_grad(set_to_none=True);z,b=forward(perm[k:k+4]);loss=loss_fn(z,torch.stack([d['y'] for d in b]),torch.stack([d['comp'] for d in b]),c['objective']);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
   model.eval();_,m=evaluate(val);a=float(m['ooc'].nanmean());r=float(m['regret'].mean());history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_ooc=a,val_regret=r,val_native=float(m['native'].nanmean())))
   if a>best_a+1e-5:best_a=a;states['accuracy']=copy.deepcopy(model.state_dict());bestepochs['accuracy']=epoch;last=epoch
   if r<best_r-1e-5:best_r=r;states['regret']=copy.deepcopy(model.state_dict());bestepochs['regret']=epoch;last=epoch
   if epoch%10==0:print('SPATIAL',name,epoch,a,r,flush=True)
   if epoch-last>=25 or time.time()>deadline:break
  result=dict(config=c,history=history,bestepochs=bestepochs,params=sum(p.numel() for p in model.parameters()),seconds=time.time()-start,selections={})
  for sel,state in states.items():
   model.load_state_dict(state);model.eval();s,m=evaluate(list(range(len(ROWS))));result['selections'][sel]=[dict(token=e['token'],log=e['log'],split=e['split'],**{k:float(v[i]) for k,v in m.items()}) for i,e in enumerate(ROWS)];np.savez_compressed(R/'metrics'/f'{name}_{sel}_pred.npz',score=s.cpu().numpy(),tokens=np.array([e['token'] for e in ROWS]));torch.save(dict(state_dict=state,config=c),R/'checkpoints'/f'{name}_{sel}.pt')
  dump(target,result);print('SPATIAL_COMPLETE',name,round(time.time()-start,1),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--configs',required=True);parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
 if a.smoke:ROWS=[e for split in ['train','val','test'] for e in [x for x in ROWS if x['split']==split][:2]]
 run(json.loads(Path(a.configs).read_text()))
