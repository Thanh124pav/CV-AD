"""Frozen-feature gradient forecasting and controlled auxiliary ranking supervision.
Future images are targets only. Real logged plan poses are supplied as queries.
"""
from common import *
from head_diagnosis import load,loss_fn,measure
from torch import nn
import torch.nn.functional as F
import copy,calendar,argparse
G=R/'intensity_gradient';DIMS=1024+1024+256+24+11

def features(current,previous,query,tr,ego):
 current=F.layer_norm(current.reshape(*current.shape[:-2],4,256),(256,)).flatten(-2);previous=F.layer_norm(previous.reshape(*previous.shape[:-2],4,256),(256,)).flatten(-2);query=F.layer_norm(query,(256,))
 if ego.ndim<query.ndim:ego=ego.unsqueeze(-2).expand(*query.shape[:-1],ego.shape[-1])
 return torch.cat([current,previous,query,tr,ego],-1)

def ablate(x,mode):
 x=x.clone()
 if mode!='history_summary':x[...,1024:2048]=0
 if mode in ['scorer_query','trajectory_only']:x[...,:1024]=0
 if mode=='trajectory_only':x[...,2048:2304]=0
 return x

class GradientHead(nn.Module):
 def __init__(self):
  super().__init__();self.shared=nn.Sequential(nn.Linear(DIMS,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,128),nn.GELU());self.cam=nn.Embedding(4,16);self.forecast=nn.Sequential(nn.Linear(148,128),nn.GELU(),nn.Linear(128,3*12*21));self.rank=nn.Linear(128,9)
 def gradient(self,x,tr,horizons):
  z=self.shared(x);b=len(x);zz=z[:,None,None].expand(b,8,4,128);cam=self.cam.weight[None,None].expand(b,8,4,16);pose=tr.reshape(b,8,3)[:,:,None].expand(b,8,4,3);time=horizons[:,:,None,None].expand(b,8,4,1)/4
  return self.forecast(torch.cat([zz,cam,pose,time],-1)).reshape(b,8,4,3,12,21)
 def ranking(self,x):return self.rank(self.shared(x))

def get_data(phase):
 rows=json.loads((G/f'cache_{phase}.json').read_text())['rows'];zs=[np.load(G/f'cache_{phase}'/f"{w['token']}.npz") for w in rows]
 if phase=='verified':assert all(str(z['feature_protocol'])=='native65_current_memory_only' for z in zs)
 def tensor(k):return torch.tensor(np.stack([z[k] for z in zs]),device='cuda',dtype=torch.float32)
 tr=tensor('trajectory').flatten(1)/torch.tensor(np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32);ego=tensor('ego')/torch.tensor([10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda');x=features(tensor('current_feature'),tensor('previous_feature'),tensor('query_feature'),tr,ego);y=tensor('target');mask=tensor('valid')[...,None,None].expand_as(y);train=torch.tensor([i for i,w in enumerate(rows) if w['split']=='train'],device='cuda');den=mask[train].sum((0,1,2,4,5)).clamp_min(1);std=((y[train].square()*mask[train]).sum((0,1,2,4,5))/den).sqrt().clamp_min(.005);scale=std[None,None,None,:,None,None];y=y/scale
 return dict(rows=rows,x=x,tr=tr,y=y,mask=mask,h=tensor('horizons'),scale=scale,spatial=tensor('current_spatial'),past=tensor('past_gradient'),prev_valid=tensor('previous_feature_valid'))

def regression(pred,y,mask,mode='both'):
 mask=mask.clone()
 if mode=='spatial':mask[:,:,:,0]=0
 elif mode in ['temporal','shuffled_temporal']:mask[:,:,:,1:]=0
 return ((pred-y).square()*mask).sum()/mask.sum().clamp_min(1)

@torch.no_grad()
def forecast_metrics(pred,data,ids):
 raw=pred*data['scale'];gt=data['y'][ids]*data['scale'];mask=data['mask'][ids];persistence=torch.zeros_like(raw);persistence[:,:,:,1:]=data['spatial'][ids,None];history=data['past'][ids,None].expand_as(raw);out={}
 for channel,name in enumerate(['It','Ix','Iy']):
  m=mask[:,:,:,channel];a=raw[:,:,:,channel];b=gt[:,:,:,channel];zero=persistence[:,:,:,channel];den=m.sum().clamp_min(1);mse=((a-b).square()*m).sum()/den;baseline=((zero-b).square()*m).sum()/den
  keep=(m>0)&(b.abs()>.02);out[name]=dict(mae=float(((a-b).abs()*m).sum()/den),rmse=float(mse.sqrt()),persistence_rmse=float(baseline.sqrt()),skill_vs_persistence=float(1-mse/baseline.clamp_min(1e-10)),past_gradient_rmse=float((((history[:,:,:,channel]-b).square()*m).sum()/den).sqrt()),active_sign_accuracy=float(((a.sign()==b.sign())&keep).sum()/keep.sum().clamp_min(1)),active_pixels=int(keep.sum()),by_horizon=[])
  for h in range(8):
   mh=m[:,h];dh=mh.sum().clamp_min(1);out[name]['by_horizon'].append(dict(seconds=float(data['h'][ids,h].mean()),valid_windows=int((mh.flatten(1).sum(1)>0).sum()),mae=float(((a[:,h]-b[:,h]).abs()*mh).sum()/dh),rmse=float((((a[:,h]-b[:,h]).square()*mh).sum()/dh).sqrt())))
 return out

def fit_probes(data,phase,deadline):
 ids={s:np.array([i for i,w in enumerate(data['rows']) if w['split']==s]) for s in ['train','val','test']};valid=data['mask'].flatten(1).sum(1).cpu().numpy()>0;ids={s:v[valid[v]] for s,v in ids.items()}
 for seed in [2,3,5]:
  for mode in ['trajectory_only','scorer_query','current_summary','history_summary']:
   name=f'{phase}_probe_{mode}_s{seed}';path=G/'metrics'/f'{name}.json'
   if path.exists():continue
   if time.time()>deadline:return
   torch.manual_seed(seed);rng=np.random.default_rng(seed);model=GradientHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);x=ablate(data['x'],mode);best=np.inf;state=None;last=0;history=[]
   for epoch in range(100):
    model.train();losses=[];perm=rng.permutation(ids['train'])
    for j in range(0,len(perm),24):
     take=torch.tensor(perm[j:j+24],device='cuda');opt.zero_grad(set_to_none=True);pred=model.gradient(x[take],data['tr'][take],data['h'][take]);loss=regression(pred,data['y'][take],data['mask'][take]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
     vals=[]
     for j in range(0,len(ids['val']),24):
      take=torch.tensor(ids['val'][j:j+24],device='cuda');vals.append(float(regression(model.gradient(x[take],data['tr'][take],data['h'][take]),data['y'][take],data['mask'][take])))
     v=float(np.mean(vals))
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val=v))
    if v<best-1e-5:best=v;state=copy.deepcopy(model.state_dict());last=epoch
    if epoch%20==0:print('GRAD_PROBE',name,epoch,v,flush=True)
    if epoch-last>=20 or time.time()>deadline:break
   assert state is not None;model.load_state_dict(state);model.eval();result=dict(name=name,mode=mode,seed=seed,phase=phase,history=history,selected_epoch=last,forecast={})
   for split in ['train','val','test']:
    take=torch.tensor(ids[split],device='cuda');pred=torch.cat([model.gradient(x[z],data['tr'][z],data['h'][z]).detach() for z in take.split(24)]);result['forecast'][split]=forecast_metrics(pred,data,take)
    if split=='test':np.savez_compressed(G/'predictions'/f'{name}.npz',prediction=pred.cpu().half().numpy(),tokens=np.array([data['rows'][i]['token'] for i in ids[split]]))
   torch.save(dict(state=state,mode=mode,phase=phase,scale=data['scale'].cpu()),G/'checkpoints'/f'{name}.pt');dump(path,result);print('GRAD_PROBE_DONE',name,result['forecast']['test']['It'],flush=True)

def fit_joint(data,phase,deadline):
 rank=load('drivor');means=[];past=[]
 for e in ROWS:
  mem=np.load(R/'temporal/cache'/f"{e['token']}.npz")['memory'].astype('float32');means.append(mem[-1].reshape(4,16,256).mean(1));past.append(mem[-2].reshape(4,16,256).mean(1))
 m=torch.tensor(np.stack(means),device='cuda')[:,None].expand(-1,201,-1,-1);p=torch.tensor(np.stack(past),device='cuda')[:,None].expand_as(m);rx=features(m,p,rank['features'][4],rank['tr'],rank['ego']);splits={s:np.array([i for i,e in enumerate(ROWS) if e['split']==s]) for s in ['train','val','test']};gtrain=np.array([i for i,w in enumerate(data['rows']) if w['split']=='train' and data['mask'][i].sum()>0]);gval=np.array([i for i,w in enumerate(data['rows']) if w['split']=='val' and data['mask'][i].sum()>0])
 # Override historical source definition: both native sets excluded from shared-OOC metric.
 rank['source']=torch.tensor(np.stack([np.isin(np.load(OLD/'candidate_bank'/f"{e['token']}.npz")['sources'][np.isfinite(np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")['oracle'])],['native','gtrs_native_top64']).astype(float) for e in ROWS]),device='cuda',dtype=torch.float32)
 for seed in [2,3,5]:
  for mode in ['none','temporal','spatial','both','shuffled_temporal','history_none','history_both']:
   name=f'{phase}_joint_{mode}_s{seed}';target=G/'metrics'/f'{name}.json'
   if target.exists():continue
   if time.time()>deadline:return
   torch.manual_seed(seed);rng=np.random.default_rng(seed);rank_rng=np.random.default_rng(seed);model=GradientHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);inputmode='history_summary' if mode.startswith('history') else 'current_summary';x=ablate(rx,inputmode);gx=ablate(data['x'],inputmode);auxmode='both' if mode.startswith('history') else mode;best=np.inf;last=0;state=None;history=[]
   shuffled=np.arange(len(data['rows']));train_logs=sorted({data['rows'][i]['log'] for i in gtrain})
   for i in gtrain:
    eligible=[j for j in gtrain if data['rows'][j]['log']!=data['rows'][i]['log']];shuffled[i]=int(rng.choice(eligible))
   for epoch in range(120):
    model.train();perm=rank_rng.permutation(splits['train']);losses=[]
    for j in range(0,len(perm),8):
     take=torch.tensor(perm[j:j+8],device='cuda');opt.zero_grad(set_to_none=True);logits=model.ranking(x[take]);rloss=loss_fn(logits,rank['y'][take],rank['comp'][take],'pair');aloss=rloss*0
     if mode not in ['none','history_none']:
      gi=torch.tensor(rng.choice(gtrain,size=8,replace=len(gtrain)<8),device='cuda');ti=torch.tensor(shuffled[gi.cpu().numpy()],device='cuda') if mode=='shuffled_temporal' else gi;forecast=model.gradient(gx[gi],data['tr'][gi],data['h'][gi]);aloss=regression(forecast,data['y'][ti],data['mask'][ti],auxmode)
     loss=rloss+.1*aloss;loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append([float(rloss.detach()),float(aloss.detach())])
    model.eval()
    with torch.no_grad():
     vi=torch.tensor(splits['val'],device='cuda');score=torch.cat([model.ranking(x[z])[...,-1] for z in vi.split(8)]);metrics=measure(score,rank['y'][vi],rank['comp'][vi],rank['source'][vi]);v=float(metrics['regret'].mean());a=float(metrics['ooc'].nanmean())
    history.append(dict(epoch=epoch,rank_loss=float(np.mean(losses,axis=0)[0]),aux_loss=float(np.mean(losses,axis=0)[1]),val_regret=v,val_ooc=a))
    if v<best-1e-5:best=v;state=copy.deepcopy(model.state_dict());last=epoch
    if epoch%20==0:print('GRAD_JOINT',name,epoch,v,a,flush=True)
    if epoch-last>=30 or time.time()>deadline:break
   assert state is not None;model.load_state_dict(state);model.eval()
   with torch.no_grad():
    scores=torch.cat([model.ranking(x[j:j+8])[...,-1] for j in range(0,len(ROWS),8)]);metrics=measure(scores,rank['y'],rank['comp'],rank['source']);result=dict(name=name,mode=mode,seed=seed,phase=phase,history=history,selected_epoch=last,aux_weight=.1,per_scene=[dict(token=e['token'],log=e['log'],split=e['split'],**{k:float(v[i]) for k,v in metrics.items()}) for i,e in enumerate(ROWS)])
    # Same forecast endpoint, independently of ranking validation selection.
    gi=torch.tensor([i for i,w in enumerate(data['rows']) if w['split']=='test'],device='cuda');pred=torch.cat([model.gradient(gx[z],data['tr'][z],data['h'][z]) for z in gi.split(24)]);result['forecast_test']=forecast_metrics(pred,data,gi)
   torch.save(dict(state=state,mode=mode,phase=phase,scale=data['scale'].cpu()),G/'checkpoints'/f'{name}.pt');np.savez_compressed(G/'predictions'/f'{name}.npz',score=scores.cpu().numpy());dump(target,result);print('GRAD_JOINT_DONE',name,flush=True)

def run(phase,which):
 torch.set_num_threads(3)
 for folder in ['metrics','checkpoints','predictions']:(G/folder).mkdir(exist_ok=True)
 deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'));data=get_data(phase)
 if which in ['probes','all']:fit_probes(data,phase,deadline)
 if which in ['joint','all']:fit_joint(data,phase,deadline)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',default='pilot');p.add_argument('--which',choices=['probes','joint','all'],default='all');a=p.parse_args();run(a.phase,a.which)
