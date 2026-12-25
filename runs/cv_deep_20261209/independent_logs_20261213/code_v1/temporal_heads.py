"""Controlled same-capacity temporal evidence readout: repeated current vs real history.
Same 256 memory tokens, learned time embeddings, head and candidate supervision.
"""
from common import *
from head_diagnosis import load,loss_fn,measure
from torch import nn
import torch.nn.functional as F
import copy
class TemporalHead(nn.Module):
 def __init__(self):
  super().__init__();self.time=nn.Parameter(torch.randn(4,1,128)*.01);self.memory=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128));self.query=nn.Sequential(nn.Linear(39,128),nn.GELU(),nn.Linear(128,128));self.out=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,9))
 def forward(self,memory,tr,ego,flow,mode):
  if mode in ['current','zero']:memory=memory[:,-1:].expand(-1,4,-1,-1)
  if mode=='zero':memory=torch.zeros_like(memory)
  if mode!='temporal_flow':flow=torch.zeros_like(flow)
  m=self.memory(memory)+self.time[None];m=m.flatten(1,2);q=self.query(torch.cat([tr,ego[:,None].expand(-1,tr.shape[1],-1),flow],-1));context=F.scaled_dot_product_attention(q[:,None],m[:,None],m[:,None])[:,0];return self.out(torch.cat([context,q],-1))
def run():
 torch.set_num_threads(4);data=load('drivor');memory=[];flow=[]
 for e in ROWS:
  z=np.load(R/'temporal/cache'/f"{e['token']}.npz");assert int(z.get('flow_version',0))==2, 'Temporal flow cache must be corrected version 2';memory.append(z['memory']);flow.append(z['candidate_flow'])
 memory=torch.tensor(np.stack(memory),device='cuda',dtype=torch.float32);flow=torch.tensor(np.stack(flow),device='cuda',dtype=torch.float32);ids={s:np.array([i for i,e in enumerate(ROWS) if e['split']==s]) for s in ['train','val','test']};deadline=float(os.environ['CV_DEADLINE']);configs=[]
 for seed in [2,3,5]:
  for objective in ['pair','hardtop','listwise']:
   for mode in ['current','temporal','temporal_flow','zero']:configs.append(dict(name=f'temporal_{mode}_{objective}_s{seed}',mode=mode,objective=objective,seed=seed,flow_version=2))
 dump(R/'configs/temporal_heads.json',configs)
 for c in configs:
  name=c['name'];target=R/'metrics'/f'{name}.json'
  if target.exists():continue
  if time.time()>deadline:break
  torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);model=TemporalHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);history=[];states={};best_a=-1;best_r=np.inf;last=0;start=time.time()
  def forward(take):
   take=torch.as_tensor(take,device='cuda');return model(memory[take],data['tr'][take],data['ego'][take],flow[take],c['mode'])
  def evaluate(take):
   take=torch.as_tensor(take,device='cuda');scores=[]
   with torch.no_grad():
    for k in range(0,len(take),8):scores.append(forward(take[k:k+8])[...,-1])
   s=torch.cat(scores);return s,measure(s,data['y'][take],data['comp'][take],data['source'][take])
  for epoch in range(160):
   model.train();perm=rng.permutation(ids['train']);losses=[]
   for startidx in range(0,len(perm),8):
    take=torch.tensor(perm[startidx:startidx+8],device='cuda');opt.zero_grad(set_to_none=True);z=forward(take);loss=loss_fn(z,data['y'][take],data['comp'][take],c['objective']);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
   model.eval();_,v=evaluate(ids['val']);a=float(v['ooc'].nanmean());r=float(v['regret'].mean());history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_ooc=a,val_regret=r,val_native=float(v['native'].nanmean())))
   if a>best_a+1e-5:best_a=a;states['accuracy']=copy.deepcopy(model.state_dict());last=epoch
   if r<best_r-1e-5:best_r=r;states['regret']=copy.deepcopy(model.state_dict());last=epoch
   if epoch%20==0:print('TEMPORAL_HEAD',name,epoch,a,r,flush=True)
   if epoch-last>=40 or time.time()>deadline:break
  result=dict(config=c,history=history,seconds=time.time()-start,selections={})
  for selection,state in states.items():
   model.load_state_dict(state);model.eval();s,m=evaluate(np.arange(len(ROWS)));result['selections'][selection]=[dict(token=e['token'],log=e['log'],split=e['split'],**{k:float(v[i]) for k,v in m.items()}) for i,e in enumerate(ROWS)];np.savez_compressed(R/'metrics'/f'{name}_{selection}_pred.npz',score=s.cpu().numpy());torch.save(dict(state_dict=state,config=c),R/'checkpoints'/f'{name}_{selection}.pt')
  dump(target,result);print('TEMPORAL_HEAD_COMPLETE',name,flush=True)
if __name__=='__main__':run()
