"""Controlled decoder readout/loss/capacity study. No encoder fine-tuning.
Same candidate labels in every setting. Val-only selection. Old test exploratory.
"""
from common import *
import argparse,copy,random
from torch import nn
import torch.nn.functional as F
class Head(nn.Module):
 def __init__(self,width):
  super().__init__();self.norm=nn.LayerNorm(256)
  self.net=nn.Linear(291,9) if width==0 else nn.Sequential(nn.Linear(291,width),nn.GELU(),nn.Linear(width,max(width//2,32)),nn.GELU(),nn.Linear(max(width//2,32),9))
 def forward(self,x,tr,ego):return self.net(torch.cat([self.norm(x),tr,ego[:,None,:].expand(-1,x.shape[1],-1)],-1))

def load(model):
 out={k:[] for k in ['tr','ego','y','comp','source','baseline','distance']};features={d:[] for d in range(1,5 if model=='drivor' else 4)}
 for e in ROWS:
  token=e['token'];b=np.load(OLD/'candidate_bank'/f'{token}.npz');o=np.load(OLD/'metrics'/f'{token}_oracle.npz');keep=np.isfinite(o['oracle']);f=np.load(OLD/'cross_bank'/f'{token}_{"drivor_depth" if model=="drivor" else "gtrs_visual_depth"}.npz')
  for d in features:features[d].append(f[f'features_{d}'][keep])
  out['tr'].append(b['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8));out['ego'].append(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1]);out['y'].append(o['oracle'][keep]);out['comp'].append(o['components'][keep]);out['distance'].append(b['native_distance'][keep])
  src=b['sources'][keep];out['source'].append((src==('native' if model=='drivor' else 'gtrs_native_top64')).astype(float))
  out['baseline'].append(b['baseline'][keep] if model=='drivor' else np.load(OLD/'cross_bank'/f'{token}_gtrs.npz')['gtrs_score'][keep])
 data={k:torch.tensor(np.stack(v),device='cuda',dtype=torch.float32) for k,v in out.items()};data['features']={d:torch.tensor(np.stack(v),device='cuda',dtype=torch.float32) for d,v in features.items()};return data

def loss_fn(logits,y,comp,objective):
 s=logits[...,-1];dy=y[:,:,None]-y[:,None,:];ds=s[:,:,None]-s[:,None,:];ok=dy.abs()>.02
 pair=F.softplus(-ds*dy.sign());rank=(pair*ok).sum()/ok.sum().clamp_min(1)
 base=rank+F.binary_cross_entropy_with_logits(s,y)+.5*F.binary_cross_entropy_with_logits(logits[...,:8],comp)
 if objective=='pair':return base
 if objective=='listwise':
  return base+2*(-(F.softmax(y/.1,dim=-1)*F.log_softmax(s/.2,dim=-1)).sum(-1)).mean()
 top=s.detach().topk(min(16,s.shape[1]),-1).indices
 hard=torch.zeros_like(s,dtype=torch.bool).scatter_(1,top,True);hard=hard[:,:,None]|hard[:,None,:]
 zero=(comp[...,:4].prod(-1)==0)
 weight=1+4*hard.float()+4*(zero[:,:,None]!=zero[:,None,:]).float()
 return base+(pair*ok*weight).sum()/(ok*weight).sum().clamp_min(1)

@torch.no_grad()
def measure(s,y,comp,native):
 ds=s[:,:,None]-s[:,None,:];dy=y[:,:,None]-y[:,None,:];valid=dy.abs()>1e-6;correct=torch.where(ds.abs()<1e-8,.5,(ds*dy>0).float())
 def acc(mask):
  mask=mask&valid;den=mask.sum((1,2));return torch.where(den>0,(correct*mask).sum((1,2))/den.clamp_min(1),torch.nan)
 new=native<.5;nat=native>.5;chosen=s.argmax(-1);idx=torch.arange(len(s),device=s.device)
 return {'ooc':acc(new[:,:,None]&new[:,None,:]),'native':acc(nat[:,:,None]&nat[:,None,:]),'regret':y.max(-1).values-y[idx,chosen], 'zero':(comp[idx,chosen,:4].prod(-1)==0).float(),'selected':y[idx,chosen]}

def run(configs):
 torch.set_num_threads(4);data_cache={};splits={split:torch.tensor([i for i,e in enumerate(ROWS) if e['split']==split],device='cuda') for split in ['train','val','test']}
 deadline=float(os.environ.get('CV_DEADLINE','1796821500'))
 for order,c in enumerate(configs):
  name=c['name'];target=R/'metrics'/f'{name}.json'
  if target.exists():continue
  if time.time()>deadline:status('allocation_buffer',last=name);break
  status('decoder_head_diagnosis',config=name,config_index=order,total_configs=len(configs));start=time.time()
  if c['model'] not in data_cache:
   data_cache={c['model']:load(c['model'])}
  data=data_cache[c['model']];torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);model=Head(c['width']).cuda();opt=torch.optim.AdamW(model.parameters(),lr=c.get('lr',.001),weight_decay=.001)
  x=data['features'][c['depth']];best_a=-1;best_r=np.inf;history=[];states={};trainids=splits['train'].cpu().numpy();lastimprove=0
  for epoch in range(c['epochs']):
   model.train();losses=[];orderids=rng.permutation(trainids)
   for startidx in range(0,len(orderids),8):
    ids=torch.as_tensor(orderids[startidx:startidx+8],device='cuda');opt.zero_grad(set_to_none=True)
    z=model(x[ids],data['tr'][ids],data['ego'][ids]);loss=loss_fn(z,data['y'][ids],data['comp'][ids],c['objective']);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
   model.eval()
   with torch.no_grad():
    vi=splits['val'];v=measure(model(x[vi],data['tr'][vi],data['ego'][vi])[...,-1],data['y'][vi],data['comp'][vi],data['source'][vi]);a=float(v['ooc'].nanmean());r=float(v['regret'].mean());na=float(v['native'].nanmean())
   history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_ooc=a,val_regret=r,val_native=na))
   if a>best_a+1e-5:best_a=a;states['accuracy']=copy.deepcopy(model.state_dict());lastimprove=epoch;acc_epoch=epoch
   if r<best_r-1e-5:best_r=r;states['regret']=copy.deepcopy(model.state_dict());lastimprove=epoch;reg_epoch=epoch
   if epoch%20==0: print('HEAD',name,epoch,'val_ooc',round(a,4),'regret',round(r,4),flush=True)
   if epoch-lastimprove>=c.get('patience',40):break
   if time.time()>deadline:break
  result=dict(config=c,history=history,params=sum(p.numel() for p in model.parameters()),seconds=time.time()-start,epochs_run=len(history),selection_epochs={'accuracy':acc_epoch,'regret':reg_epoch},selections={})
  for selection,state in states.items():
   model.load_state_dict(state);model.eval();pred=[]
   with torch.no_grad():
    for i in range(0,len(ROWS),16):pred.append(model(x[i:i+16],data['tr'][i:i+16],data['ego'][i:i+16])[...,-1])
    s=torch.cat(pred);m=measure(s,data['y'],data['comp'],data['source']);per=[]
    for i,e in enumerate(ROWS):per.append(dict(token=e['token'],log=e['log'],split=e['split'],**{k:float(v[i]) for k,v in m.items()}))
   result['selections'][selection]=per
   np.savez_compressed(R/'metrics'/f'{name}_{selection}_pred.npz',score=s.cpu().numpy(),tokens=np.array([e['token'] for e in ROWS]))
   torch.save(dict(state_dict=state,config=c,selection=selection),R/'checkpoints'/f'{name}_{selection}.pt')
  dump(target,result);print('HEAD_COMPLETE',name,'seconds',round(result['seconds'],1),'epochs',len(history),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--configs',required=True);a=parser.parse_args();run(json.loads(Path(a.configs).read_text()))
