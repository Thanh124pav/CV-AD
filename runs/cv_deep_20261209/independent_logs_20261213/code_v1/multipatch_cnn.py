"""Exploratory multi-patch label learning: dose/geometry/additive-CNN/joint-CNN."""
from multipatch_labels import OUT,ROOT,P,dump,save
from patch_interaction_bruteforce import bootstrap
import os,sys,json,time,hashlib,random
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
MODELS=['dose_mlp','geometry_mlp','additive_cnn','joint_cnn_mlp'];SEEDS=[11,23,47];EPOCHS=40

class Encoder(nn.Module):
 def __init__(self,channels,dim):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(channels,16,3,2,1),nn.SiLU(),nn.Conv2d(16,32,3,2,1),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(256,dim),nn.SiLU())
 def forward(self,x):return self.net(x)

class Model(nn.Module):
 def __init__(self,kind,ego_dim):
  super().__init__();self.kind=kind
  if kind=='dose_mlp':self.dose=nn.Sequential(nn.Linear(20,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,6));return
  self.patch=Encoder(6,64);self.global_encoder=Encoder(3,32);self.scene=nn.Sequential(nn.Linear(128+ego_dim,64),nn.SiLU());self.phi=nn.Sequential(nn.Linear(64+6+64+2,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU());self.rho=nn.Sequential(nn.Linear(128+64,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,6));self.additive=nn.Linear(64,6)
 def encode(self,patches,global_images,geometry,ego):
  b=len(ego)
  if self.kind=='dose_mlp':return None
  if self.kind=='geometry_mlp':patch=torch.zeros((b,5,64),device=ego.device);glob=torch.zeros((b,128),device=ego.device)
  else:patch=self.patch(patches.flatten(0,1)).reshape(b,5,64);glob=self.global_encoder(global_images.flatten(0,1)).reshape(b,128)
  scene=self.scene(torch.cat([glob,ego],-1));return torch.cat([patch,geometry,scene[:,None].expand(-1,5,-1)],-1),scene
 def features(self,v):
  pair=torch.stack([v[...,i]*v[...,j] for i in range(5) for j in range(i+1,5)],-1);return torch.cat([v,v*v,pair],-1)
 def forward(self,encoded,v):
  # Shapes Bscene x Nprofile x5. Each patch uses shared parameters; set pooling
  # preserves predictions when patches/geometry/visibility permute together.
  if self.kind=='dose_mlp':return self.dose(self.features(v))-self.dose(torch.zeros_like(self.features(v)))
  base,scene=encoded;b,n=v.shape[:2];base=base[:,None].expand(-1,n,-1,-1);zero=torch.zeros_like(v);tok=self.phi(torch.cat([base,v[...,None],v[...,None]**2],-1));origin=self.phi(torch.cat([base,zero[...,None],zero[...,None]],-1))
  if self.kind=='additive_cnn':return (self.additive(tok)-self.additive(origin)).sum(2)
  def aggregate(x):return torch.cat([x.sum(2),x.max(2).values,scene[:,None].expand(-1,n,-1)],-1)
  return self.rho(aggregate(tok))-self.rho(aggregate(origin))


def data():
 rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];trainrows=[e for e in rows if e['split']=='train'];egos=np.stack([np.load(OUT/'inputs'/f"{e['token']}.npz")['ego'] for e in trainrows]);mu=egos.mean(0);std=egos.std(0).clip(.1);result=[]
 mean=torch.tensor([.485,.456,.406]*2,device='cuda')[:,None,None];sd=torch.tensor([.229,.224,.225]*2,device='cuda')[:,None,None]
 for e in rows:
  z=np.load(OUT/'labels'/f"{e['token']}.npz");im=np.load(OUT/'inputs'/f"{e['token']}.npz");p=torch.tensor(im['patches'],device='cuda',dtype=torch.float32)/255;g=torch.tensor(im['global_images'],device='cuda',dtype=torch.float32)/255;y=z['targets'];v=z['profiles'];ix=z['source_indices'];old=np.load(P/'runs/cv_deep_20261209/patch_interaction_bruteforce_20261212/metrics'/f"{e['token']}.npz");base={k:float(old[k][0]) for k in ['quality','native','regret','zero']};result.append(dict(**e,patches=(p-mean)/sd,global_images=(g-mean[:3])/sd[:3],geometry=torch.tensor(im['geometry'],device='cuda'),ego=torch.tensor((im['ego']-mu)/std,device='cuda'),v=torch.tensor(v,device='cuda'),y=torch.tensor(np.nan_to_num(y),device='cuda'),mask=torch.tensor(np.isfinite(y),device='cuda'),raw=y,profiles=v,active=z['active_count'],by_order={k:np.flatnonzero(z['active_count']==k) for k in range(1,6)},ternary=np.isin(v,[-1.,0.,1.]).all(1),baseline=base))
 train=[e for e in result if e['split']=='train' and np.isfinite(e['raw'][0,0])];scale=np.sqrt(np.nanmean(np.stack([np.nanmean(e['raw']**2,axis=0) for e in train]),axis=0)).clip(.01);dump(OUT/'TRAIN_NORMALIZATION.json',dict(ego_mean=mu.tolist(),ego_std=std.tolist(),target_rms=scale.tolist(),source='train-only scene-weighted'))
 return result,torch.tensor(scale,device='cuda',dtype=torch.float32)


def encoded(model,entries):
 return model.encode(*[torch.stack([e[k] for e in entries]) for k in ['patches','global_images','geometry','ego']])

@torch.inference_mode()
def predict(model,e,scale):
 model.eval();enc=encoded(model,[e]);values=[]
 for j in range(0,len(e['v']),512):values.append((model(enc,e['v'][j:j+512][None])[0]*scale).cpu().numpy())
 return np.concatenate(values)

@torch.inference_mode()
def validation(model,rows,scale):
 losses=[]
 for e in rows:
  if not np.isfinite(e['raw'][0,0]):continue
  p=predict(model,e,scale);losses.append(np.mean((p[:,0]-e['raw'][:,0])**2))
 return float(np.mean(losses))


def fit(kind,seed,rows,scale):
 dest=OUT/'models';dest.mkdir(exist_ok=True);path=dest/f'{kind}_{seed}.pt';meta=dest/f'{kind}_{seed}.json'
 if path.exists() and meta.exists():return json.loads(meta.read_text())
 torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);rng=np.random.default_rng(seed);model=Model(kind,len(rows[0]['ego'])).cuda();optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3);train=[e for e in rows if e['split']=='train' and np.isfinite(e['raw'][0,0])];val=[e for e in rows if e['split']=='val'];best=float('inf');history=[];start=time.time()
 for epoch in range(1,EPOCHS+1):
  model.train();order=rng.permutation(len(train));losses=[]
  for start_idx in range(0,len(order),4):
   entries=[train[i] for i in order[start_idx:start_idx+4]];indices=[]
   for e in entries:
    k=rng.integers(1,6,size=32);indices.append(np.array([rng.choice(e['by_order'][int(o)]) for o in k]))
   vis=torch.stack([e['v'][ix] for e,ix in zip(entries,indices)]);y=torch.stack([e['y'][ix] for e,ix in zip(entries,indices)]);mask=torch.stack([e['mask'][ix] for e,ix in zip(entries,indices)]);pred=model(encoded(model,entries),vis);err=F.smooth_l1_loss(pred,y/scale,reduction='none');loss=(err*mask).sum()/mask.sum().clamp_min(1);optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();losses.append(float(loss.detach()))
  if epoch==1 or epoch%5==0:
   mse=validation(model,val,scale);history.append(dict(epoch=epoch,training_loss=float(np.mean(losses)),validation_quality_mse=mse));print('CNN_EPOCH',kind,seed,epoch,round(mse,8),round(time.time()-start,1),flush=True)
   if mse<best:
    best=mse;torch.save(model.state_dict(),path);selected_epoch=epoch
 result=dict(kind=kind,seed=seed,selected_epoch=selected_epoch,validation_quality_mse=best,seconds=time.time()-start,history=history,sha256=hashlib.sha256(path.read_bytes()).hexdigest());dump(meta,result);return result


def summarize_predictions(rows,preds):
 per=[];labels=[];orderstats=[]
 for e,p in zip(rows,preds):
  y=e['raw'];v=e['profiles'];eligible=np.isfinite(y[:,0]);score=p[:,0];valid=e['ternary'];allowed=valid&(score>0)&(p[:,3]>=-.01)&(p[:,4]<=0)&(p[:,5]<=.005);idx=int(np.argmax(np.where(allowed,score,-np.inf))) if allowed.any() else 0;free=int(np.argmax(np.where(valid,score,-np.inf)));base=dict(token=e['token'],log=e['log'],split=e['split']);base['choice_index']=idx;base['visibility']=v[idx].tolist();base['free_choice_index']=free
  for k,j in [('quality',0),('native',3),('regret',4),('zero',5)]:base[k]=float(y[idx,j]);base[k+'_free']=float(y[free,j])
  base['quality_mse']=float(np.mean((p[eligible,0]-y[eligible,0])**2)) if eligible.any() else None;per.append(base)
  for k in [1,2,3,4,5]:
   take=eligible&(e['active']==k)
   if not take.any():continue
   for j,name in [(0,'quality'),(1,'interaction'),(2,'higher_order')]:
    if name=='higher_order' and k<=2:continue
    target=y[take,j]>=.005;auc=float(roc_auc_score(target,p[take,j])) if len(np.unique(target))==2 else None;orderstats.append(dict(**{k:base[k] for k in ['token','log','split']},order=k,target=name,mae=float(np.mean(abs(y[take,j]-p[take,j]))),positive_prevalence=float(target.mean()),auc=auc,profiles=int(take.sum())))
 summary={}
 for split in ['train','val','test']:
  ss=[r for r in per if r['split']==split];summary[split]=dict(scenes=len(ss),nonidentity_choices=sum(r['choice_index']!=0 for r in ss),paired_changes={k:bootstrap([r[k] for r in ss],[r['log'] for r in ss]) for k in ['quality','native','regret','zero','quality_free']},quality_mse=float(np.mean([r['quality_mse'] for r in ss if r['quality_mse'] is not None])))
 return dict(summary=summary,per_scene=per,per_order_label_metrics=orderstats)


def main():
 while not (OUT/'LABELS_DONE.json').exists() or not (OUT/'INPUTS_DONE.json').exists():time.sleep(5)
 torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;rows,scale=data();history=[]
 # Architecture sanity: identity, set permutation, additive model interaction.
 example=next(e for e in rows if e['split']=='train');m=Model('joint_cnn_mlp',len(example['ego'])).cuda().eval();v=torch.tensor([[[1.,-1.,0.,.5,0.]]],device='cuda');enc=encoded(m,[example]);zero=m(enc,torch.zeros_like(v));assert float(zero.abs().max())==0
 perm=[3,1,4,0,2];im=example['patches'][perm][None];glob=example['global_images'][None];geo=example['geometry'][perm][None];eg=example['ego'][None];a=m(enc,v);b=m(m.encode(im,glob,geo,eg),v[:,:,perm]);assert torch.allclose(a,b,atol=1e-6);add=Model('additive_cnn',len(example['ego'])).cuda().eval();en=encoded(add,[example]);joint=add(en,v);single=sum(add(en,v*torch.nn.functional.one_hot(torch.tensor(f,device='cuda'),5)) for f in range(5));assert torch.allclose(joint,single,atol=1e-6);dump(OUT/'CNN_SELFCHECK.json',dict(passed=True,checks=['identity exactly zero','joint set permutation invariance','additive control equals sum of isolated interventions']))
 del m,add
 for kind in MODELS:
  for seed in SEEDS:history.append(fit(kind,seed,rows,scale))
 dump(OUT/'MODEL_SELECTION_DONE.json',dict(checkpoints=history,selected_by='validationqualityMSE only; test not used in fitting/earlystopping',source_sha256=hashlib.sha256(__import__('pathlib').Path(__file__).read_bytes()).hexdigest(),scope='Exploratory: previous study has already used these test logs. Requires newlogs for confirmation.'))
 pred_dir=OUT/'predictions';pred_dir.mkdir(exist_ok=True);reports={}
 for kind in MODELS:
  seedpred=[]
  for seed in SEEDS:
   model=Model(kind,len(rows[0]['ego'])).cuda();model.load_state_dict(torch.load(OUT/'models'/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True));model.eval();preds=[predict(model,e,scale) for e in rows];seedpred.append(preds);reports[f'{kind}_{seed}']=summarize_predictions(rows,preds);dump(pred_dir/f'{kind}_{seed}.json',reports[f'{kind}_{seed}']);del model
  preds=[np.mean([values[i] for values in seedpred],axis=0) for i in range(len(rows))];reports[kind]=summarize_predictions(rows,preds);dump(pred_dir/f'{kind}_ensemble.json',reports[kind]);print('CNN_RESULT',kind,json.dumps(reports[kind]['summary']),flush=True)
 dump(OUT/'CNN_RESULTS.json',dict(scope='Exploratory3seedCNN study. Every checkpoint selected on validation only. Test already used in prior study, so no fresh confirmation. Selection over same243ternaryprofiles in every scene; predicted guards, no oracle atselection. Metrics target real scorer changes; these are not rollouts or closedloop.',architectures=MODELS,seeds=SEEDS,results={k:v['summary'] for k,v in reports.items()},target_names=['quality','interaction_vs_additive','beyond_pair','native','regret','invalid'],order_label_metrics={k:v['per_order_label_metrics'] for k,v in reports.items() if k in MODELS}));dump(OUT/'CNN_DONE.json',dict(models=12,seeds=SEEDS,epochs=EPOCHS));print('CNN_STUDY_DONE',flush=True)

if __name__=='__main__':main()
