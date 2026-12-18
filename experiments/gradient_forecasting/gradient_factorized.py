"""Separate temporal magnitude and sign: avoid interpreting signed-MSE shrinkage as absence of information."""
from gradient_heads import *
from gradient_dense_heads import DenseHead
G=R/'intensity_gradient';D=G/'dense'
def loss_factor(pred,truth,mask):
 # pred B,H,C,3,Y,X, truth B,H,C,Y,X. Outputs log-magnitude, sign-logit, active-logit.
 mag=F.softplus(pred[:,:,:,0]);active=(truth.abs()>.02).float();den=mask.sum().clamp_min(1);a=F.smooth_l1_loss(mag,torch.log1p(truth.abs()/.05),reduction='none');b=F.binary_cross_entropy_with_logits(pred[:,:,:,1],(truth>0).float(),reduction='none');c=F.binary_cross_entropy_with_logits(pred[:,:,:,2],active,reduction='none');return (a*mask).sum()/den+(b*mask*active).sum()/(mask*active).sum().clamp_min(1)+.25*(c*mask).sum()/den
@torch.no_grad()
def metrics(pred,truth,mask,prior):
 mag=torch.expm1(F.softplus(pred[:,:,:,0]).clamp_max(5))*.05;sign=pred[:,:,:,1].sigmoid();active=(truth.abs()>.02)&(mask>0);den=mask.sum().clamp_min(1);mse=((mag-truth.abs()).square()*mask).sum()/den;bmse=((prior-truth.abs()).square()*mask).sum()/den;out=dict(magnitude_rmse=float(mse.sqrt()),train_mean_magnitude_rmse=float(bmse.sqrt()),magnitude_skill=float(1-mse/bmse.clamp_min(1e-8)),active_sign_accuracy=float((((sign>.5)==(truth>0))&active).sum()/active.sum().clamp_min(1)),signed_rmse=float(((((mag*(2*sign-1)-truth).square())*mask).sum()/den).sqrt()),horizons=[])
 for h in range(8):
  m=mask[:,h];a=active[:,h];out['horizons'].append(dict(horizon_s=(h+1)*.5,magnitude_rmse=float((((mag[:,h]-truth[:,h].abs()).square()*m).sum()/m.sum().clamp_min(1)).sqrt()),sign_accuracy=float(((((sign[:,h]>.5)==(truth[:,h]>0))&a).sum()/a.sum().clamp_min(1)))))
 return out

def run(which):
 torch.set_num_threads(3);data=get_data('verified');truth=data['y'][:,:,:,0]*data['scale'][0,0,0,0,0,0];mask=data['mask'][:,:,:,0];splits={s:np.array([i for i,w in enumerate(data['rows']) if w['split']==s]) for s in ['train','val','test']};deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'));prior=(truth[splits['train']].abs()*mask[splits['train']]).sum(0)/mask[splits['train']].sum(0).clamp_min(1)
 if which=='pooled':
  for seed in [2,3,5]:
   for mode in ['trajectory_only','scorer_query','current_summary','history_summary']:
    name=f'verified_factored_{mode}_s{seed}';path=G/'metrics'/f'{name}.json'
    if path.exists():continue
    if time.time()>deadline:return
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=GradientHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);x=ablate(data['x'],mode);best=np.inf;state=None;last=0;history=[]
    def forward(take):return model.gradient(x[take],data['tr'][take],data['h'][take])
    for epoch in range(80):
     model.train();perm=rng.permutation(splits['train'])
     for j in range(0,len(perm),24):
      take=torch.tensor(perm[j:j+24],device='cuda');opt.zero_grad(set_to_none=True);loss=loss_factor(forward(take),truth[take],mask[take]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
     model.eval()
     with torch.no_grad():
      take=torch.tensor(splits['val'],device='cuda');val=np.mean([float(loss_factor(forward(z),truth[z],mask[z])) for z in take.split(24)])
     history.append(dict(epoch=epoch,val=float(val)))
     if val<best-1e-5:best=val;state=copy.deepcopy(model.state_dict());last=epoch
     if epoch%20==0:print('FACTORED',name,epoch,val,flush=True)
     if epoch-last>=15 or time.time()>deadline:break
    model.load_state_dict(state);model.eval();take=torch.tensor(splits['test'],device='cuda')
    with torch.no_grad():pred=torch.cat([forward(z) for z in take.split(24)]);result=metrics(pred,truth[take],mask[take],prior[None])
    dump(path,dict(name=name,mode=mode,seed=seed,history=history,selected_epoch=last,forecast=result));torch.save(dict(state=state,mode=mode),G/'checkpoints'/f'{name}.pt');print('FACTORED_DONE',name,result,flush=True)
 else:
  meta=json.loads((G/'dense_cache.json').read_text())['rows'];available={w['token'] for w in meta};indices=[];cues=[]
  for i,w in enumerate(data['rows']):
   if w['token'] not in available:continue
   z=np.load(D/f"{w['token']}_cues.npz")
   if not bool(z['previous_ready']):continue
   indices.append(i);cues.append({k:z[k] for k in z.files})
  indices=np.array(indices);rows=[data['rows'][i] for i in indices];local={s:np.array([i for i,w in enumerate(rows) if w['split']==s]) for s in splits};current=torch.tensor(np.stack([np.load(D/f"{w['token']}.npz")['patch12'] for w in rows]),device='cuda');previous=torch.tensor(np.stack([np.load(D/f"{str(z['previous_token'])}.npz")['patch12'] for z in cues]),device='cuda');idx=torch.tensor(indices,device='cuda');cv=torch.cat([(data['past'][idx]/data['scale'][:,0]).permute(0,1,3,4,2),torch.tensor(np.stack([z['flow'] for z in cues]),device='cuda')/20],-1);poses=data['tr'][idx].reshape(-1,8,3);horizons=data['h'][idx];y=truth[idx];m=mask[idx]
  for seed in [2,3,5]:
   for mode in ['current','history','cv_history']:
    name=f'verified_factored_dense_{mode}_s{seed}';path=G/'metrics'/f'{name}.json'
    if path.exists():continue
    if time.time()>deadline:return
    torch.manual_seed(seed);rng=np.random.default_rng(seed);model=DenseHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);best=np.inf;last=0;state=None;history=[]
    def forward(ids,hs):return model(current[ids],previous[ids],cv[ids],poses[ids,hs],horizons[ids,hs],mode)
    for epoch in range(60):
     model.train();perm=rng.permutation(local['train'])
     for j in range(0,len(perm),16):
      ids=torch.tensor(perm[j:j+16],device='cuda');hs=torch.tensor(rng.integers(8,size=len(ids)),device='cuda');opt.zero_grad(set_to_none=True);pred=forward(ids,hs)[:,None];loss=loss_factor(pred,y[ids,hs][:,None],m[ids,hs][:,None]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
     model.eval();vs=[]
     with torch.no_grad():
      for j in range(0,len(local['val']),16):
       ids=torch.tensor(local['val'][j:j+16],device='cuda')
       for h in [0,1,3,7]:
        hs=torch.full_like(ids,h);vs.append(float(loss_factor(forward(ids,hs)[:,None],y[ids,hs][:,None],m[ids,hs][:,None])))
     v=float(np.mean(vs));history.append(dict(epoch=epoch,val=v))
     if v<best-1e-5:best=v;state=copy.deepcopy(model.state_dict());last=epoch
     if epoch%20==0:print('FACTORED_DENSE',name,epoch,v,flush=True)
     if epoch-last>=12 or time.time()>deadline:break
    model.load_state_dict(state);model.eval();ids=torch.tensor(local['test'],device='cuda');pred=[]
    with torch.no_grad():
     for h in range(8):pred.append(torch.cat([forward(z,torch.full_like(z,h)) for z in ids.split(16)]))
     pred=torch.stack(pred,1);result=metrics(pred,y[ids],m[ids],prior[None])
    dump(path,dict(name=name,mode=mode,seed=seed,history=history,selected_epoch=last,forecast=result));torch.save(dict(state=state,mode=mode),G/'checkpoints'/f'{name}.pt');print('FACTORED_DENSE_DONE',name,result,flush=True)
 subprocess.run([sys.executable,'experiments/gradient_forecasting/gradient_factorized_report.py'],cwd=P,check=True)
if __name__=='__main__':
 import subprocess
 run(sys.argv[1] if len(sys.argv)>1 else 'pooled')
