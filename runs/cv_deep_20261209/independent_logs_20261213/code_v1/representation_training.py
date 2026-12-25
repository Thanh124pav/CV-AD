"""Separate readout, decoder utilization and visual representation adaptation.
Train-only annotation auxiliary losses: object semantics/geometry and same-track
cross-view/temporal supervised feature matching. Inference uses images/ego/trajectory.
Original trajectory generator and candidate bank remain frozen and separate.
"""
from common import *
import argparse,copy
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from build_bank import load_model,image_input
from head_diagnosis import Head,loss_fn,measure

def preload():
 images=[];data=[];trackmap={};classmap={'vehicle':0,'pedestrian':1,'bicycle':2,'generic_object':3,'traffic_cone':4,'barrier':5,'czone_sign':6}
 for n,e in enumerate(ROWS):
  image,_,_=image_input(e);images.append(image[0].half().cpu());b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");z=np.load(R/'objects'/f"{e['token']}.npz");keep=np.where(np.isfinite(o['oracle']))[0]
  rows=z['objects'];weights=np.zeros((len(rows),1008),np.float32);meta=[]
  for j,row in enumerate(rows):
   oi,cam=map(int,row[:2]);lo=row[2:4];hi=row[4:6];x0,y0=np.maximum(np.floor(lo/[1148,672]*[21,12]).astype(int),0);x1,y1=np.minimum(np.ceil(hi/[1148,672]*[21,12]).astype(int),[21,12]);w=weights[j].reshape(4,12,21);w[cam,y0:y1,x0:x1]=1;weights[j]/=max(weights[j].sum(),1)
   token=str(z['tracks'][oi]);trackmap.setdefault(token,len(trackmap));meta.append([classmap.get(str(z['names'][oi]),3),np.log1p(row[6])/4,np.log1p(row[7])/3,trackmap[token],float(np.prod(hi-lo)>=256)])
  item={k:torch.tensor(v,device='cuda',dtype=torch.float32) for k,v in dict(fulltr=b['trajectories'],tr=b['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),ego=b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],raw_ego=b['ego'][-1],y=o['oracle'][keep],comp=o['components'][keep],source=(b['sources'][keep]=='native').astype(float),roi_weights=weights,roi_targets=np.asarray(meta).reshape(-1,5)).items()};item['keep']=torch.tensor(keep,device='cuda');data.append(item)
  if n%25==0:print('PRELOAD_IMAGES',n+1,flush=True)
 return torch.stack(images).cuda(),data

class Auxiliary(nn.Module):
 def __init__(self):
  super().__init__();self.semantic=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,128),nn.GELU(),nn.Linear(128,9));self.match=nn.Sequential(nn.Linear(384,256),nn.GELU(),nn.Linear(256,128))

def auxiliary_loss(aux,patches,batch,semantic,matching):
 feats=[];targets=[]
 for patch,d in zip(patches,batch):
  if d['roi_weights'].shape[0]:feats.append(d['roi_weights']@patch.float());targets.append(d['roi_targets'])
 if not feats:return patches.sum()*0,dict(semantic=0.,matching=0.,positive_pairs=0)
 f=torch.cat(feats);t=torch.cat(targets);valid=t[:,4]>.5;f=f[valid];t=t[valid];loss=f.sum()*0;stats={}
 if semantic and len(f):
  pred=aux.semantic(f);sl=F.cross_entropy(pred[:,:7],t[:,0].long())+F.smooth_l1_loss(pred[:,7:],t[:,1:3]);loss=loss+sl;stats['semantic']=float(sl.detach())
 if matching and len(f)>1:
  emb=F.normalize(aux.match(f),dim=-1);sim=(emb@emb.T)/.1;eye=torch.eye(len(f),device=f.device,dtype=torch.bool);pos=(t[:,3,None]==t[None,:,3])&~eye;has=pos.any(-1)
  if has.any():
   logp=F.log_softmax(sim.masked_fill(eye,-1e4),dim=-1);cl=(-(logp*pos).sum(-1)/pos.sum(-1).clamp_min(1))[has].mean();loss=loss+cl;stats['matching']=float(cl.detach());stats['positive_pairs']=int(pos.sum())
 return loss,stats

def configure_checkpoint(vit):
 # The original imported implementation lacks checkpoint_seq. Wrap each block
 # explicitly with the installed torch checkpoint API; inference is unchanged.
 for block in vit.blocks:
  original=block.forward
  def forward(x,*args,original=original,**kwargs):
   if torch.is_grad_enabled():return checkpoint(lambda z:original(z,*args,**kwargs),x,use_reentrant=False)
   return original(x,*args,**kwargs)
  block.forward=forward

def run(configs):
 torch.set_num_threads(4);images,data=preload();deadline=float(os.environ['CV_DEADLINE']);train=[i for i,e in enumerate(ROWS) if e['split']=='train'];val=[i for i,e in enumerate(ROWS) if e['split']=='val'];device='cuda';frozen_scenes=None
 neighbors={i:sorted([j for j in train if ROWS[j]['log']==ROWS[i]['log'] and j!=i],key=lambda j:abs(ROWS[j]['index']-ROWS[i]['index'])) for i in train}
 for c in configs:
  name=c['name'];target=R/'metrics'/f'{name}.json'
  if target.exists():continue
  if time.time()>deadline:break
  status('representation_adaptation',config=name);torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);model=load_model();model.eval();vit=model.image_backbone.model.lora_vit;mode=c['mode'];head=Head(128).cuda();aux=Auxiliary().cuda()
  for p in model.parameters():p.requires_grad_(False)
  if mode.startswith('lora'):
   for n,p in vit.named_parameters():
    if '.linear_a_' in n or '.linear_b_' in n:p.requires_grad_(True)
   configure_checkpoint(vit)
  if mode=='decoder':
   for p in model.scorer_attention.parameters():p.requires_grad_(True)
  trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
  if mode.startswith('lora'):assert len(trainable)>0,'LoRA parameters were not enabled'
  opt=torch.optim.AdamW([{'params':head.parameters(),'lr':.001},{'params':aux.parameters(),'lr':.001},{'params':[p for n,p in trainable],'lr':c['lr']}],weight_decay=.001)
  captured={};patchstart=16+vit.num_prefix_tokens;gh,gw=vit.patch_embed.grid_size
  def tap(m,inp,out):
   p=F.layer_norm(out,(out.shape[-1],))[:,patchstart:].reshape(-1,gh,gw,384).permute(0,3,1,2);p=F.adaptive_avg_pool2d(p,(12,21)).flatten(2).transpose(1,2);captured['patch']=p.reshape(-1,1008,384)
  handle=vit.blocks[-1].register_forward_hook(tap)
  if not mode.startswith('lora') and frozen_scenes is None:
   fs=[]
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for i in range(0,len(ROWS),2):fs.append(model.image_backbone(images[i:i+2].float(),model.scene_embeds.repeat(min(2,len(ROWS)-i),1,1,1)).detach())
   frozen_scenes=torch.cat(fs);print('FROZEN_SCENE_CACHE',tuple(frozen_scenes.shape),flush=True)
  def forward(ids,training=False):
   batch=[data[i] for i in ids];bsize=len(ids);tr=torch.stack([d['fulltr'] for d in batch]);raw_ego=torch.stack([d['raw_ego'] for d in batch]);captured.clear()
   if mode.startswith('lora'):scene=model.image_backbone(images[ids].float(),model.scene_embeds.repeat(bsize,1,1,1))
   else:scene=frozen_scenes[ids]
   et=model.hist_encoding(raw_ego)[:,None];x=model.pos_embed(tr.flatten(-2));x=model.scorer_attention(x,scene)+et;x=torch.stack([v[d['keep']] for v,d in zip(x,batch)])
   z=head(x,torch.stack([d['tr'] for d in batch]),torch.stack([d['ego'] for d in batch]))
   return z,batch,captured.get('patch')
  def evaluate(ids):
   scores=[]
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
    for start in range(0,len(ids),2):
     z,_,_=forward(ids[start:start+2]);scores.append(z[...,-1].float())
   s=torch.cat(scores);batch=[data[i] for i in ids];m=measure(s,torch.stack([d['y'] for d in batch]),torch.stack([d['comp'] for d in batch]),torch.stack([d['source'] for d in batch]));return s,m
  best_a=-1;best_r=np.inf;beststeps={};states={};history=[];start=time.time();lastimprove=0
  def snapshot():return dict(head={k:v.detach().clone() for k,v in head.state_dict().items()},aux={k:v.detach().clone() for k,v in aux.state_dict().items()},adapted={n:p.detach().clone() for n,p in trainable})
  resume_path=R/'checkpoints'/f'{name}_latest.pt';start_step=0;elapsed_before=0
  if resume_path.exists():
   saved=torch.load(resume_path,map_location='cuda',weights_only=False);assert saved['config']==c, 'Resume config mismatch';head.load_state_dict(saved['current']['head']);aux.load_state_dict(saved['current']['aux'])
   with torch.no_grad():
    for n,p in trainable:p.copy_(saved['current']['adapted'][n])
   opt.load_state_dict(saved['optimizer']);states=saved['states'];beststeps=saved['beststeps'];best_a=saved['best_a'];best_r=saved['best_r'];history=saved['history'];lastimprove=saved['lastimprove'];rng.bit_generator.state=saved['numpy_rng'];torch.set_rng_state(saved['torch_rng'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']]);start_step=saved['step']+1;elapsed_before=saved['elapsed'];print('REP_RESUME',name,start_step,flush=True)
  try:
   for step in range(start_step,c['steps']):
    if time.time()>deadline:break
    i=int(rng.choice(train));other=neighbors[i][0] if neighbors[i] else int(rng.choice(train));ids=[i,other];head.train();aux.train();opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16):
     z,batch,patch=forward(ids,True);y=torch.stack([d['y'] for d in batch]);comp=torch.stack([d['comp'] for d in batch]);loss=loss_fn(z.float(),y,comp,c['objective']);aloss=loss*0;astats={}
     if patch is not None and mode in ['lora_semantic','lora_matching','lora_both']:aloss,astats=auxiliary_loss(aux,patch,batch,mode in ['lora_semantic','lora_both'],mode in ['lora_matching','lora_both'])
     total=loss+c.get('aux_weight',.2)*aloss
    if not torch.isfinite(total):raise RuntimeError('Non-finite training loss')
    total.backward();nn.utils.clip_grad_norm_([p for group in opt.param_groups for p in group['params']],5);opt.step()
    if step%25==0:print('REP_STEP',name,step,'rank_loss',round(float(loss.detach()),4),'aux',astats,'GB',round(torch.cuda.max_memory_allocated()/1e9,1),flush=True)
    if step%100==0 or step==c['steps']-1:
     head.eval();aux.eval();_,m=evaluate(val);a=float(m['ooc'].nanmean());r=float(m['regret'].mean());na=float(m['native'].nanmean());history.append(dict(step=step,loss=float(loss.detach()),aux=astats,val_ooc=a,val_regret=r,val_native=na,seconds=time.time()-start))
     if a>best_a+1e-5:best_a=a;states['accuracy']=snapshot();beststeps['accuracy']=step;lastimprove=step
     if r<best_r-1e-5:best_r=r;states['regret']=snapshot();beststeps['regret']=step;lastimprove=step
     # Durable snapshots permit recovery after allocation/preemption.
     for sel,state in states.items():torch.save(dict(config=c,state=state,step=beststeps[sel]),R/'checkpoints'/f'{name}_{sel}.pt')
     dump(R/'metrics'/f'{name}_progress.json',dict(config=c,history=history,beststeps=beststeps,trainable_parameters=sum(p.numel() for n,p in trainable)))
     temporary=resume_path.with_suffix('.partial');torch.save(dict(config=c,step=step,current=snapshot(),optimizer=opt.state_dict(),states=states,beststeps=beststeps,best_a=best_a,best_r=best_r,history=history,lastimprove=lastimprove,numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),elapsed=elapsed_before+time.time()-start),temporary);temporary.replace(resume_path)
     print('REP_VAL',name,step,a,r,flush=True)
     if step-lastimprove>=c.get('patience_steps',800):break
   result=dict(config=c,history=history,seconds=elapsed_before+time.time()-start,trainable_parameters=sum(p.numel() for n,p in trainable),beststeps=beststeps,selections={})
   for sel,state in states.items():
    head.load_state_dict(state['head']);aux.load_state_dict(state['aux'])
    with torch.no_grad():
     for n,p in trainable:p.copy_(state['adapted'][n])
    head.eval();aux.eval();s,m=evaluate(list(range(len(ROWS))));result['selections'][sel]=[dict(token=e['token'],log=e['log'],split=e['split'],**{k:float(v[i]) for k,v in m.items()}) for i,e in enumerate(ROWS)];np.savez_compressed(R/'metrics'/f'{name}_{sel}_pred.npz',score=s.cpu().numpy(),tokens=np.array([e['token'] for e in ROWS]))
   dump(target,result);print('REP_COMPLETE',name,round(time.time()-start),flush=True)
  finally:handle.remove()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--configs',required=True);parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
 if a.smoke:
  ROWS=[e for split in ['train','val','test'] for e in [x for x in ROWS if x['split']==split][:2]]
 run(json.loads(Path(a.configs).read_text()))
