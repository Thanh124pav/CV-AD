"""Independent residual-recurrence and post-normalization patch-value interventions.
No training. Validation selects each branch; old-test sweep is exploratory.
Prior14log cohort reused for replication (outcomes previously opened Dec9).
"""
from common import *
from build_bank import load_model,image_input,corridor_weights
import argparse,fcntl
OUT=R/'late_layer_followup_20261211';OUT.mkdir(exist_ok=True)
METRICS=['ooc','quality','native','regret','zero','order_flip']

def labels(e,root=None):
 if root is None:
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.flatnonzero(np.isfinite(o['oracle']));y=o['oracle'][keep];c=o['components'][keep]
 else:
  b=np.load(root/'candidate_bank'/f"{e['token']}.npz");o=np.load(root/'oracle'/f"{e['token']}.npz");keep=o['labelled_indices'];y=o['oracle'];c=o['components'];assert len(y)==len(keep)
 return b,keep,y,c

def measure(s,clean,b,keep,y,c):
 s=s[keep];base=clean[keep];oo=~np.isin(b['sources'][keep],['native','gtrs_native_top64']);valid=np.prod(c[:,:4],axis=1)==1;chosen=s.argmax()
 return dict(ooc=pair_accuracy(s[oo],y[oo]),quality=pair_accuracy(s[oo&valid],y[oo&valid]),native=pair_accuracy(s[~oo],y[~oo]),regret=float(y.max()-y[chosen]),zero=float(np.prod(c[chosen,:4])==0),order_flip=1-pair_accuracy(s[oo],base[oo]))

def paired(records,method,reference,split):
 base={r['token']:r for r in records if r['split']==split and r['method']==reference};rows=[r for r in records if r['split']==split and r['method']==method and r['token'] in base];out={}
 for m in METRICS:
  vals=[(r['log'],r[m]-base[r['token']][m]) for r in rows if np.isfinite(r[m]) and np.isfinite(base[r['token']][m])];logs=sorted({l for l,v in vals})
  if not logs:continue
  sums=np.array([sum(v for l,v in vals if l==log) for log in logs]);n=np.array([sum(l==log for l,v in vals) for log in logs]);draw=np.random.default_rng(813).integers(len(logs),size=(4000,len(logs)));boot=sums[draw].sum(1)/n[draw].sum(1);out[m]=dict(delta=float(np.mean([v for l,v in vals])),ci95=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(vals),logs=len(logs))
 return out

def references(method):
 if method.startswith('recur_'):
  _,kind,layer,beta=method.split('_');return ['clean',f'recur_random{kind}_{layer}_{beta}']
 # value_KIND_lX_aX_pX ; all-patches control has no fraction.
 _,kind,layer,alpha,fraction=method.split('_');return ['clean',f'value_random17_{layer}_{alpha}_{fraction}',f'value_random29_{layer}_{alpha}_{fraction}',f'value_lowgrad_{layer}_{alpha}_{fraction}',f'value_all_{layer}_{alpha}']

def report(records,final=False):
 groups={}
 for split in ['val','test','replication']:
  for method in sorted({r['method'] for r in records if r['split']==split}):
   rows=[r for r in records if r['split']==split and r['method']==method];groups[split+'/'+method]=dict(n=len(rows),**{m:float(np.nanmean([r[m] for r in rows])) for m in METRICS})
 dump(OUT/'metrics.json',dict(summary=groups,per_scene=records))
 if not (OUT/'selection.json').exists():
  assert len({r['token'] for r in records if r['split']=='val'})==sum(e['split']=='val' for e in ROWS)
  base=groups['val/clean'];selection={}
  for arm in ['recurrence','value']:
   prefix='recur_' if arm=='recurrence' else 'value_';validkinds=['recur_all_','recur_scene_','recur_patch_'] if arm=='recurrence' else ['value_grad_','value_geometry_'];options=[(k[4:],v) for k,v in groups.items() if k.startswith('val/') and any(k[4:].startswith(x) for x in validkinds) and (arm!='value' or '_a0.75_' not in k)];best=max(options,key=lambda kv:(kv[1]['quality'],-kv[1]['regret']));passing=[(k,v) for k,v in options if v['quality']-base['quality']>=.02 and v['native']>=base['native']-.01 and v['regret']<=base['regret']]
   selection[arm]=dict(diagnostic_best=best[0],validation=best[1],passed_joint_gate=bool(passing),gated_best=max(passing,key=lambda kv:(kv[1]['quality'],-kv[1]['regret']))[0] if passing else None)
  dump(OUT/'selection.json',dict(selected=selection,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),rule='Val quality maximized; controls never eligible; tie-break lower regret. Separate joint gate +2ppquality/native loss<=1pp/nonworse regret. No post-test reselection.'))
 selection=json.loads((OUT/'selection.json').read_text())['selected'];contrasts={}
 for arm,z in selection.items():
  for method in set([z['diagnostic_best']]+([z['gated_best']] if z['gated_best'] else [])):
   for split in ['val','test','replication']:
    for ref in references(method):
     if split+'/'+method in groups and split+'/'+ref in groups:contrasts[split+'/'+method+'_vs_'+ref]=paired(records,method,ref,split)
 dump(OUT/'paired.json',contrasts)
 lines=['# Late-layer follow-up: gated recurrence and patch-value amplification','Frozen original DrivoR, fixed candidate bank. Two arms run separately, never combined. Replication14logs were already opened in prior studies; not a new sealed holdout. Validation-only selection.','Method | split | N | quality % | OOC % | native % | regret x100','---|---|---:|---:|---:|---:|---:']
 show={'clean'}
 for arm,z in selection.items():
  for method in [z['diagnostic_best']]+([z['gated_best']] if z['gated_best'] else []):show.update([method,*references(method)])
 for k,v in groups.items():
  split,method=k.split('/',1)
  if method in show:lines.append(f'{method} | {split} | {v["n"]} | {100*v["quality"]:.2f} | {100*v["ooc"]:.2f} | {100*v["native"]:.2f} | {100*v["regret"]:.2f}')
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 if final:dump(OUT/'DONE.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scenes_by_split={s:len({r['token'] for r in records if r['split']==s}) for s in ['val','test','replication']}))
 return selection

def main(a):
 lock=open(OUT/'worker.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(4);torch.manual_seed(73);model=load_model().eval();model.requires_grad_(False);enc=model.image_backbone;vit=enc.model.lora_vit;layers=list(range(8,12));prefix=enc.num_prefix_tokens;start=prefix+vit.num_prefix_tokens;assert len(vit.blocks)==12 and not enc.focus_front_cam and not enc.use_feature_pooling
 config=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),layers=[9,10,11,12],recurrence_betas=[.05,.1,.25,.5,1.],recurrence='x_l + beta*(block_l(x_l)-x_l); separately entire sequence / scene tokens only / image patches only; norm-matched random residual control per token',value_alphas=[.75,1.25,1.5,2.],negative_dose_control='.75 suppression excluded from amplification selection',value_fractions=[.1,.25],value='Scale selected patch V outputs of frozen qkv AFTER input LayerNorm at block l; Q/K unchanged; prefix V unchanged; no recurrence. Contributions affect all queries via existing attention.',importance='abs(V*d(clean top1-runnerup scorer margin)/dV) summed channels; computed clean once per layer. Geometry proxy: current top8-score candidate corridor union (calibration, plans, current scorer only). Both per-camera fixed-cardinality topk.',controls=['random17','random29','lowgrad','all patches'],selection='old29val only; diagnostic best plus joint +2ppquality/nonworse regret/native>=baseline-1pp gate; separate arms',replication='Prior103scenes14logs, labels already viewed Dec9. Reused-log replication, NOT new sealed test.',scope='No weight training, candidate generator/search unchanged. Scores use full577context, metrics201labelled/common73OOC. Old-test per-layer curves exploratory.',smoke_limit=a.limit)
 if not (OUT/'protocol.json').exists():dump(OUT/'protocol.json',config)
 records=[];old=[(None,e) for split in ['val','test'] for e in ROWS if e['split']==split];roots=[R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()];fresh=[(root,dict(e,split='replication')) for root in roots for e in json.loads((root/'data/manifest.json').read_text())['scenes']];entries=old+fresh
 if a.limit:entries=entries[:a.limit]
 for si,(root,e) in enumerate(entries):
  split=e['split'];folder=OUT/split;folder.mkdir(exist_ok=True);target=folder/f"{e['token']}.npz";b,keep,y,c=labels(e,root);chosen=None
  if root is not None:
   selection=json.loads((OUT/'selection.json').read_text())['selected'];chosen={'clean'}
   for z in selection.values():
    for method in [z['diagnostic_best']]+([z['gated_best']] if z['gated_best'] else []):chosen.update([method,*references(method)])
  if target.exists():
   with np.load(target) as z:
    for method in z.files:
     if method=='clean' or method.startswith(('recur_','value_')):records.append(dict(token=e['token'],log=e['log'],split=split,method=method,**measure(z[method],z['clean'],b,keep,y,c)))
   continue
  tic=time.time();image,ks,rts=image_input(e);tr=torch.from_numpy(b['trajectories'])[None].cuda();ego=torch.from_numpy(b['ego'][-1])[None].cuda()
  with torch.no_grad():et=model.hist_encoding(ego)[:,None]
  inputs={};outputs={};handles=[]
  for l in layers:
   handles.append(vit.blocks[l].register_forward_pre_hook(lambda m,args,l=l:inputs.__setitem__(l,args[0].detach().clone())))
   handles.append(vit.blocks[l].register_forward_hook(lambda m,args,x,l=l:outputs.__setitem__(l,x.detach().clone())))
  with torch.no_grad():scene=enc(image,model.scene_embeds.repeat(1,1,1,1));clean=model._score_trajectories(tr,scene,et)[0]
  for h in handles:h.remove()
  base_error=float((clean-torch.from_numpy(b['baseline']).cuda()).abs().max());assert base_error<2e-4,base_error
  top=clean.topk(2).indices;out=dict(clean=clean.cpu().numpy(),baseline_error=np.array(base_error));audits={}
  with torch.no_grad():
   cw=corridor_weights(tr[0,clean.topk(8).indices],ks,rts).amax(0);gh,gw=vit.patch_embed.grid_size;geo=torch.nn.functional.interpolate(cw[:,None],(gh,gw),mode='bilinear',align_corners=False)[:,0].flatten(1)
  def score(x,l):
   for block in vit.blocks[l+1:]:x=block(x)
   x=enc.neck(vit.norm(x)[:,:prefix]);memory=x.reshape(1,-1,x.shape[-1]);return model._score_trajectories(tr,memory,et)[0]
  def wanted(name):return chosen is None or name in chosen
  for l in layers:
   if chosen is not None and not any(f'_l{l+1}_' in k for k in chosen):continue
   with torch.no_grad():
    replay=score(outputs[l],l);assert float((replay-clean).abs().max())<2e-4
    delta=vit.blocks[l](outputs[l])-outputs[l];noise=torch.randn(delta.shape,device=delta.device,generator=torch.Generator(device='cuda').manual_seed(91));noise=noise/(noise.norm(dim=-1,keepdim=True)+1e-8)*delta.norm(dim=-1,keepdim=True)
    for beta in config['recurrence_betas']:
     for kind in ['all','scene','patch','randomall','randomscene','randompatch']:
      tag=f'recur_{kind}_l{l+1}_b{beta}'
      if not wanted(tag):continue
      d=noise if kind.startswith('random') else delta;x=outputs[l].clone()
      if kind in ['scene','randomscene']:x[:,:prefix]+=beta*d[:,:prefix]
      elif kind in ['patch','randompatch']:x[:,start:]+=beta*d[:,start:]
      else:x+=beta*d
      out[tag]=score(x,l).cpu().numpy()
    # beta0 exact control; no residual perturbation.
    audits[f'recurrence_zero_l{l+1}']=float((score(outputs[l]+0*delta,l)-clean).abs().max())
   # Capture V activation and its actual scorer gradient at this attention block.
   box={}
   def capture(m,args,x):box['qkv']=x
   h=vit.blocks[l].attn.qkv.register_forward_hook(capture)
   try:
    x=inputs[l].detach().requires_grad_(True);pred=score(vit.blocks[l](x),l);qkv=box['qkv'];grad=torch.autograd.grad(pred[top[0]]-pred[top[1]],qkv)[0];dim=qkv.shape[-1]//3;imp=(qkv.detach()[:,start:,2*dim:]*grad[:,start:,2*dim:]).abs().sum(-1);out[f'saliency_l{l+1}']=imp.cpu().numpy();del x,pred,grad,qkv
   finally:h.remove()
   with torch.no_grad():
    n=imp.shape[1];orders={'grad':imp.argsort(dim=1,descending=True,stable=True),'lowgrad':imp.argsort(dim=1,stable=True),'geometry':geo.argsort(dim=1,descending=True,stable=True)}
    for seed in [17,29]:orders[f'random{seed}']=torch.rand(imp.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(seed)).argsort(dim=1)
    def value_score(mask,alpha):
     def edit(m,args,x):
      z=x.clone();z[:,start:,2*dim:]*=1+(alpha-1)*mask[:,:,None];return z
     h=vit.blocks[l].attn.qkv.register_forward_hook(edit)
     try:return score(vit.blocks[l](inputs[l]),l)
     finally:h.remove()
    audits[f'value_alpha1_l{l+1}']=float((value_score(torch.ones_like(imp),1)-clean).abs().max());assert audits[f'value_alpha1_l{l+1}']<2e-4
    for alpha in config['value_alphas']:
     for fraction in config['value_fractions']:
      k=max(1,round(n*fraction))
      for kind,order in orders.items():
       tag=f'value_{kind}_l{l+1}_a{alpha}_p{fraction}'
       if not wanted(tag):continue
       mask=torch.zeros_like(imp).scatter_(1,order[:,:k],1);out[tag]=value_score(mask,alpha).cpu().numpy()
     tag=f'value_all_l{l+1}_a{alpha}'
     if wanted(tag):out[tag]=value_score(torch.ones_like(imp),alpha).cpu().numpy()
   print('FOLLOWUP_LAYER',si+1,split,e['token'],l+1,round(time.time()-tic,1),flush=True)
  assert all(v<2e-4 for v in audits.values());out['audit_max_noop_error']=np.array(max(audits.values()));tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(target)
  for method,s in out.items():
   if method=='clean' or method.startswith(('recur_','value_')):records.append(dict(token=e['token'],log=e['log'],split=split,method=method,**measure(s,out['clean'],b,keep,y,c)))
  dump(OUT/'status.json',dict(scene=si+1,total=len(entries),split=split,token=e['token'],seconds=time.time()-tic));print('FOLLOWUP_SCENE_DONE',si+1,len(entries),split,round(time.time()-tic,1),flush=True)
  if si+1==len(entries) or entries[si+1][1]['split']!=split:
   if sum(r['split']=='val' and r['method']=='clean' for r in records)==29:report(records)
 if a.limit:dump(OUT/'SMOKE_DONE.json',dict(scenes=len(entries),records=len(records)))
 else:report(records,final=True)
 print('FOLLOWUP_DONE',len(entries),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);main(p.parse_args())
