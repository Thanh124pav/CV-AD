"""Spatially preserved early/late gradient probes, with current-image positive control."""
from gradient_heads import *
D=G/'dense'
class DenseHead(nn.Module):
 def __init__(self):
  super().__init__();self.cam=nn.Embedding(4,8);self.net=nn.Sequential(nn.Linear(787,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,3))
 def forward(self,current,previous,cv,tr,h,mode):
  current=F.layer_norm(current.float(),(384,));previous=F.layer_norm(previous.float(),(384,));b=len(current)
  if mode in ['current','zero']:previous=torch.zeros_like(previous)
  if mode=='zero':current=torch.zeros_like(current)
  if mode!='cv_history':cv=torch.zeros_like(cv)
  y,x=torch.meshgrid(torch.linspace(-1,1,12,device=current.device),torch.linspace(-1,1,21,device=current.device),indexing='ij');pos=torch.stack([x,y],-1)[None,None].expand(b,4,12,21,2);cam=self.cam.weight[None,:,None,None].expand(b,4,12,21,8);pose=tr[:,None,None,None].expand(b,4,12,21,3);time=h[:,None,None,None,None].expand(b,4,12,21,1)/4
  out=self.net(torch.cat([current,previous,cv,pose,time,pos,cam],-1));return out.permute(0,1,4,2,3)

def run(phase):
 torch.set_num_threads(3);deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'));data=get_data(phase);meta=json.loads((G/'dense_cache.json').read_text())['rows'];available={w['token'] for w in meta};take=[];cues=[]
 for i,w in enumerate(data['rows']):
  if w['token'] not in available:continue
  z=np.load(D/f"{w['token']}_cues.npz")
  if not bool(z['previous_ready']):continue
  take.append(i);cues.append({k:z[k] for k in z.files})
 take=np.array(take);rows=[data['rows'][i] for i in take];splits={s:np.array([i for i,w in enumerate(rows) if w['split']==s]) for s in ['train','val','test']};ti=torch.tensor(take,device='cuda');scale=data['scale'];target=torch.cat([data['past'][ti,None]/scale,data['y'][ti]],1);mask=torch.cat([torch.ones_like(data['past'][ti,None]),data['mask'][ti]],1);poses=torch.cat([torch.zeros(len(take),1,3,device='cuda'),data['tr'][ti].reshape(-1,8,3)],1);horizons=torch.cat([torch.zeros(len(take),1,device='cuda'),data['h'][ti]],1)
 flow=torch.tensor(np.stack([z['flow'] for z in cues]),device='cuda')/20;past=data['past'][ti]/scale[:,0];cv=torch.cat([past.permute(0,1,3,4,2),flow],-1);roi=torch.tensor(np.stack([z['moving_object_roi'] for z in cues]),device='cuda');physics=torch.tensor(np.stack([z['photometric_It'] for z in cues]),device='cuda');valid_h=[np.flatnonzero(mask[i].flatten(1).sum(1).cpu().numpy()>0) for i in range(len(rows))]
 # Same windows, targets, capacity and minibatch schedule for all feature modes/depths.
 for depth in [3,12]:
  current=torch.tensor(np.stack([np.load(D/f"{w['token']}.npz")[f'patch{depth}'] for w in rows]),device='cuda');previous=torch.tensor(np.stack([np.load(D/f"{str(z['previous_token'])}.npz")[f'patch{depth}'] for z in cues]),device='cuda')
  for seed in [2,3,5]:
   for mode in ['zero','current','history','cv_history']:
    name=f'{phase}_dense_d{depth}_{mode}_s{seed}';path=G/'metrics'/f'{name}.json'
    if path.exists():continue
    if time.time()>deadline:return
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=DenseHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);best=np.inf;last=0;state=None;history=[]
    def forward(ids,hs):return model(current[ids],previous[ids],cv[ids],poses[ids,hs],horizons[ids,hs],mode)
    for epoch in range(70):
     model.train();losses=[];perm=rng.permutation(splits['train'])
     for j in range(0,len(perm),16):
      arr=perm[j:j+16];ids=torch.tensor(arr,device='cuda');hs=torch.tensor([int(rng.choice(valid_h[i])) for i in arr],device='cuda');opt.zero_grad(set_to_none=True);pred=forward(ids,hs);m=mask[ids,hs];loss=((pred-target[ids,hs]).square()*m).sum()/m.sum().clamp_min(1);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
     model.eval();vs=[]
     with torch.no_grad():
      for j in range(0,len(splits['val']),16):
       ids=torch.tensor(splits['val'][j:j+16],device='cuda')
       for h in [0,1,2,4,8]:
        hs=torch.full_like(ids,h);pred=forward(ids,hs);m=mask[ids,hs]
        if m.sum()>0:vs.append(float(((pred-target[ids,hs]).square()*m).sum()/m.sum()))
     v=float(np.mean(vs));history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val=v))
     if v<best-1e-5:best=v;state=copy.deepcopy(model.state_dict());last=epoch
     if epoch%20==0:print('DENSE_GRAD',name,epoch,v,flush=True)
     if epoch-last>=15 or time.time()>deadline:break
    assert state is not None;model.load_state_dict(state);model.eval();ids=torch.tensor(splits['test'],device='cuda');preds=[]
    with torch.no_grad():
     for h in range(9):preds.append(torch.cat([forward(z,torch.full_like(z,h)) for z in ids.split(16)]))
    prediction=torch.stack(preds,1);gt=target[ids]*scale;raw=prediction*scale;m=mask[ids];current_mae=((raw[:,0,:,1:]-gt[:,0,:,1:]).abs()*m[:,0,:,1:]).sum()/m[:,0,:,1:].sum().clamp_min(1);zero_mae=(gt[:,0,:,1:].abs()*m[:,0,:,1:]).sum()/m[:,0,:,1:].sum().clamp_min(1);result=dict(name=name,phase=phase,depth=depth,seed=seed,mode=mode,windows=len(rows),split_windows={s:len(v) for s,v in splits.items()},history=history,selected_epoch=last,current_spatial_mae=float(current_mae),current_spatial_zero_mae=float(zero_mae),forecast_test=forecast_metrics(prediction[:,1:],data,ti[ids]))
    for label,region in [('moving_gt_roi',roi[ids]),('outside_moving_gt_roi',1-roi[ids])]:
     active=region*m[:,1:,:,0];err=(raw[:,1:,:,0]-gt[:,1:,:,0]);den=active.sum().clamp_min(1);result[label]=dict(It_mae=float((err.abs()*active).sum()/den),It_rmse=float((err.square()*active).sum().div(den).sqrt()),pixels=int(active.sum()))
    for h in [0,1,7]:
     valid=m[:,h+1,:,0];den=valid.sum().clamp_min(1);err=physics[ids]-gt[:,h+1,:,0];result[f'photometric_baseline_h{h+1}_rmse']=float(((err.square()*valid).sum()/den).sqrt())
    torch.save(dict(state=state,mode=mode,depth=depth,phase=phase,scale=scale.cpu()),G/'checkpoints'/f'{name}.pt');np.savez_compressed(G/'predictions'/f'{name}.npz',prediction=prediction.cpu().half().numpy(),tokens=np.array([rows[i]['token'] for i in splits['test']]));dump(path,result);print('DENSE_GRAD_DONE',name,'currentMAE',float(current_mae),'futureItRMSE',result['forecast_test']['It']['rmse'],flush=True)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'pilot')
