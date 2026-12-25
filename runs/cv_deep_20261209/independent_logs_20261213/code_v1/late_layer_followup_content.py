"""Visual-content specificity and score-component diagnostics for selected V gain.
All controls use identical masks/edited per-token V norm. Surrogates fit only train.
"""
from late_layer_followup import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
C=OUT/'content';C.mkdir(exist_ok=True)
KEYS=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','time_to_collision_within_bound','ego_progress','comfort']

def terms(comp):
 risk=sum(w*(-np.logaddexp(0,-comp[:,i])) for i,w in enumerate([10,13,6]));p=np.exp(-np.logaddexp(0,-comp[:,3:]));quality=np.log(p@np.array([14,15,2]));return risk,quality

def features(comp):
 risk=-np.logaddexp(0,-comp[:,:3]);p=np.exp(-np.logaddexp(0,-comp[:,3:]));return np.c_[risk,p,terms(comp)[1]]

def run():
 while not (OUT/'cem/TRAJECTORIES_DONE.json').exists():time.sleep(5)
 method=json.loads((OUT/'selection.json').read_text())['selected']['value']['gated_best'];assert method
 _,kind,layer,astr,pstr=method.split('_');l=int(layer[1:])-1;alpha=float(astr[1:]);fraction=float(pstr[1:]);assert kind=='grad'
 dump(C/'protocol.json',dict(teacher=method,controls='Same current Q/K, same saliency mask and selected-token V norm=alpha*original norm. Actual-current V versus blends with row-permuted current V / different-log speed-matched train-image V / random directions, rescaled to same total V norm. Prefix V untouched.',donor='Nearest current ego speed among old train scenes from other logs; no object/future annotation inputs.',surrogates='Fit original-score affine and original7component ridge to teacher scores on89train scenes, no oracle targets. Ridge selected by teacher-score RMSE on29validation; test/replication never used for fitting.',scope='Content perturbations test specificity, not physical counterfactual correctness. Strong changes can cause distribution shift; no single control establishes causality.'))
 torch.set_num_threads(4);model=load_model().eval();model.requires_grad_(False);enc=model.image_backbone;vit=enc.model.lora_vit;prefix=enc.num_prefix_tokens;start=prefix+vit.num_prefix_tokens;donorcache={};train=[e for e in ROWS if e['split']=='train'];trainmeta=[]
 for e in train:
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");trainmeta.append((e,float(np.linalg.norm(b['ego'][-1,3:5]))))
 entries=[(None,e) for split in ['train','val','test'] for e in ROWS if e['split']==split]
 for root in [R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()]:entries += [(root,dict(e,split='replication')) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
 def donor_values(e):
  if e['token'] not in donorcache:
   image,_,_=image_input(e);tap={};h=vit.blocks[l].attn.qkv.register_forward_hook(lambda m,args,x:tap.update(v=x.detach()[:,:,x.shape[-1]*2//3:].half().cpu()))
   with torch.no_grad():enc(image,model.scene_embeds.repeat(1,1,1,1))
   h.remove();donorcache[e['token']]=tap['v'][:,start:]
  return donorcache[e['token']].cuda().float()
 for si,(root,e) in enumerate(entries):
  folder=C/e['split'];folder.mkdir(exist_ok=True);target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None];tap={};h=vit.blocks[l].register_forward_pre_hook(lambda m,args:tap.update(x=args[0].detach().clone()))
  with torch.no_grad():memory0=enc(image,model.scene_embeds.repeat(1,1,1,1));et=model.hist_encoding(ego)[:,None];clean=model._score_trajectories(tr,memory0,et)[0]
  h.remove();assert float((clean-torch.tensor(b['baseline'],device='cuda')).abs().max())<2e-4
  def memory(x):
   for block in vit.blocks[l+1:]:x=block(x)
   x=enc.neck(vit.norm(x)[:,:prefix]);return x.reshape(1,-1,x.shape[-1])
  box={};h=vit.blocks[l].attn.qkv.register_forward_hook(lambda m,args,x:box.update(q=x))
  try:
   x=tap['x'].detach().requires_grad_(True);s=model._score_trajectories(tr,memory(vit.blocks[l](x)),et)[0];ids=s.topk(2).indices;q=box['q'];dim=q.shape[-1]//3;grad=torch.autograd.grad(s[ids[0]]-s[ids[1]],q)[0];v=q.detach()[:,start:,2*dim:];sal=(v*grad[:,start:,2*dim:]).abs().sum(-1)
  finally:h.remove()
  n=sal.shape[1];k=max(1,round(n*fraction));mask=torch.zeros_like(sal,dtype=torch.bool).scatter_(1,sal.argsort(dim=1,descending=True,stable=True)[:,:k],True);speed=float(np.linalg.norm(b['ego'][-1,3:5]));donor=min((t for t in trainmeta if t[0]['log']!=e['log']),key=lambda t:abs(t[1]-speed))[0];dv=donor_values(donor);gh,gw=vit.patch_embed.grid_size;index=np.arange(n).reshape(gh,gw);rng=np.random.default_rng(37);index=np.stack([np.stack([rng.permutation(row) for row in index]) for cam in range(4)]);shuffled=v.gather(1,torch.tensor(index.reshape(4,n),device='cuda')[:,:,None].expand(-1,-1,v.shape[-1]));noise=torch.randn(v.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(17));norm=v.norm(dim=-1,keepdim=True);controls={'value_current':v,'value_rowshuffle':shuffled,'value_donor':dv,'value_noise':noise};out=dict(clean=clean.cpu().numpy(),donor=np.array(donor['token']),mask=np.packbits(mask.cpu().numpy(),axis=1));captured={}
  h=model.scorer.register_forward_hook(lambda m,args,x:captured.update({key:value.detach() for key,value in x[0].items()}))
  with torch.no_grad():
   model._score_trajectories(tr,memory0,et);out['components_clean']=np.stack([captured[key][0].float().cpu().numpy() for key in KEYS],axis=-1)
   for label,direction in controls.items():
    if label=='value_current':edited=alpha*v
    else:
     blended=v+(alpha-1)*direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-8)*norm;edited=blended/blended.norm(dim=-1,keepdim=True).clamp_min(1e-8)*alpha*norm
    normerr=float(((edited.norm(dim=-1)-alpha*norm[...,0]).abs()/(alpha*norm[...,0]).clamp_min(1e-6)).max());assert normerr<1e-5,normerr
    def edit(m,args,x):
     y=x.clone();y[:,start:,2*dim:]=torch.where(mask[:,:,None],edited,y[:,start:,2*dim:]);return y
    qh=vit.blocks[l].attn.qkv.register_forward_hook(edit)
    try:score=model._score_trajectories(tr,memory(vit.blocks[l](tap['x'])),et)[0]
    finally:qh.remove()
    out[label]=score.cpu().numpy();out['components_'+label]=np.stack([captured[key][0].float().cpu().numpy() for key in KEYS],axis=-1);r,qterm=terms(out['components_'+label]);assert np.max(abs(r+qterm-out[label]))<2e-4
   replay=OUT/e['split']/f"{e['token']}.npz"
   if replay.exists():
    with np.load(replay) as prior:assert float(abs(out['value_current']-prior[method]).max())<2e-4
  h.remove();tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(target);dump(C/'status.json',dict(scene=si+1,total=len(entries),split=e['split'],token=e['token']));print('CONTENT_SCENE_DONE',si+1,len(entries),e['split'],flush=True)
 # Recoverability of intervention from existing scorer outputs, without oracle supervision.
 data={}
 for split in ['train','val']:
  xs=[];ys=[];base=[]
  for root,e in entries:
   if e['split']!=split:continue
   z=np.load(C/split/f"{e['token']}.npz");xs.append(features(z['components_clean']));ys.append(z['value_current']);base.append(z['clean'])
  data[split]=(np.concatenate(xs),np.concatenate(ys),np.concatenate(base))
 scaler=StandardScaler().fit(data['train'][0]);ridge=[]
 for strength in [1e-6,.001,.1,1.,10.,100.]:
  m=Ridge(alpha=strength).fit(scaler.transform(data['train'][0]),data['train'][1]);rmse=float(np.sqrt(np.mean((m.predict(scaler.transform(data['val'][0]))-data['val'][1])**2)));ridge.append((rmse,strength,m))
 rmse,strength,m=min(ridge,key=lambda x:x[0]);affine=Ridge(alpha=1e-6).fit(data['train'][2][:,None],data['train'][1]);dump(C/'surrogate_selection.json',dict(ridge_alpha=strength,val_teacher_rmse=rmse,feature_names=['logNOC','logDAC','logDDC','TTC','EP','comfort','qualityComposite'],weights=m.coef_.tolist(),intercept=float(m.intercept_),affine_weight=float(affine.coef_[0]),affine_intercept=float(affine.intercept_),scope='Teacher-score regression, train only, alpha val teacher-RMSE; not oracle-supervised and not a trained CV model.'))
 records=[];fixrows=[]
 for root,e in entries:
  if e['split']=='train':continue
  b,keep,y,c=labels(e,root);z=np.load(C/e['split']/f"{e['token']}.npz");scores={name:z[name] for name in ['clean','value_current','value_rowshuffle','value_donor','value_noise']};scores['component_surrogate']=m.predict(scaler.transform(features(z['components_clean'])));scores['affine_surrogate']=affine.predict(z['clean'][:,None]);br,bq=terms(z['components_clean']);nr,nq=terms(z['components_value_current']);scores['risk_change_only']=nr+bq;scores['quality_change_only']=br+nq
  for name,s in scores.items():records.append(dict(token=e['token'],log=e['log'],split=e['split'],method=name,**measure(s,z['clean'],b,keep,y,c)))
  oo=~np.isin(b['sources'][keep],['native','gtrs_native_top64']);valid=np.prod(c[:,:4],axis=1)==1;i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];ok=(abs(dy)>1e-6)&oo[i]&oo[j]&valid[i]&valid[j];correct={name:(s[keep][i]-s[keep][j])*dy>0 for name,s in scores.items()};fixed=ok&~correct['clean']&correct['value_current'];harmed=ok&correct['clean']&~correct['value_current'];fixrows.append(dict(token=e['token'],log=e['log'],split=e['split'],eligible_pairs=int(ok.sum()),fixed_pairs=int(fixed.sum()),harmed_pairs=int(harmed.sum()),fixed_risk_only_sufficient=int((fixed&correct['risk_change_only']).sum()),fixed_quality_only_sufficient=int((fixed&correct['quality_change_only']).sum()),fixed_neither_alone_sufficient=int((fixed&~correct['risk_change_only']&~correct['quality_change_only']).sum())))
 groups={}
 for split in ['val','test','replication']:
  for method in sorted({r['method'] for r in records}):
   rows=[r for r in records if r['method']==method and r['split']==split];groups[split+'/'+method]=dict(n=len(rows),**{metric:float(np.nanmean([r[metric] for r in rows])) for metric in METRICS})
 contrasts={}
 for split in ['test','replication']:
  for method in ['value_current','value_rowshuffle','value_donor','value_noise','component_surrogate','risk_change_only','quality_change_only']:
   for ref in ['clean','value_current']:
    if method!=ref:contrasts[f'{split}/{method}_vs_{ref}']=paired(records,method,ref,split)
 dump(C/'RESULTS.json',dict(summary=groups,paired=contrasts,per_scene=records));dump(C/'COMPONENT_FIXES.json',dict(per_scene=fixrows,interpretation='Risk-only/quality-only are counterfactual score-term recompositions for diagnosis, not physical scene counterfactuals. Sufficiency counts can overlap; no causal attribution from overlap alone.'))
 lines=['# Visual-content and score-component controls','Same selected V mask/alpha, equal edited-token norm. Controls change direction/content; they can introduce distribution shift and are not physical counterfactuals. Surrogates fit only89train, choose ridge by29val teacher-score RMSE.','Method | split | quality % | OOC % | regret x100','---|---|---:|---:|---:']
 for key,v in groups.items():
  split,method=key.split('/',1);lines.append(f'{method} | {split} | {100*v["quality"]:.2f} | {100*v["ooc"]:.2f} | {100*v["regret"]:.2f}')
 (C/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(C/'DONE.json',dict(scenes=len(entries)));print('CONTENT_REPORT_DONE',flush=True)
if __name__=='__main__':run()
