"""Downstream unchanged CEM; attribution context and score-scale controls.
Uses only frozen plans/current observations to construct masks and calibration.
"""
from late_layer_followup import *
from navsim.agents.utils import cem_utils as cu
from build_bank import dcs
CEM_SEED=int(os.environ.get('CV_CEM_SEED','2'));CEM=OUT/('cem_risk_hybrid' if CEM_SEED==2 else f'cem_risk_hybrid_s{CEM_SEED}');CEM.mkdir(exist_ok=True)

def run():
 while not (OUT/'selection.json').exists():time.sleep(5)
 selected=json.loads((OUT/'selection.json').read_text())['selected']['value'];method=selected['gated_best']
 if not method:dump(CEM/'SKIPPED.json',dict(reason='Value intervention failed old-validation joint gate'));return
 # Avoid competing GPU kernels with the main sweep.
 while not (OUT/'content/DONE.json').exists():time.sleep(5)
 _,kind,layer,astr,pstr=method.split('_');assert kind=='grad';l=int(layer[1:])-1;alpha=float(astr[1:]);fraction=float(pstr[1:]);methods=['original_toad','hybrid_original_risk','hybrid_min_risk']
 dump(CEM/'protocol.json',dict(selected_by_old_validation=method,methods=methods,importance='Clean scorer top1-vs-runnerup V saliency, either native64 reference or fixed original577bank; no oracle. Native64 mask is deployable without first running original search. Bank mask uses original search bank and is an extra-compute/context control.',calibration='Per-scene native64 edited scores matched to original mean/std, affine positive scale frozen throughout CEM; observations/plans/scores only, no labels. Raw branch separates comfort-cost relative weighting.',optimizer=f'Same native64/anchor; CEM seed{CEM_SEED},5generations64samples8elites,comfort .05. Cached baseline was seed2; exact replay asserted only for seed2.',evaluation='Follow-up mechanism hypothesis motivated by first CEM tail failures: retain original risk, enhance quality only.29val and103prior scenes reused, NOT an independent confirmation; no oracle-based per-scene guard. Min-risk uses more conservative of original/edited log-risk. No tuning of ratios or masks.'))
 torch.set_num_threads(4);model=load_model().eval();model.requires_grad_(False);enc=model.image_backbone;vit=enc.model.lora_vit;prefix=enc.num_prefix_tokens;start=prefix+vit.num_prefix_tokens
 capture={}
 capture_handle=model.scorer.register_forward_hook(lambda m,args,x:capture.update({k:v for k,v in x[0].items()}))
 def risk():return sum(w*torch.nn.functional.logsigmoid(capture[k]) for w,k in [(10,'no_at_fault_collisions'),(13,'drivable_area_compliance'),(6,'driving_direction_compliance')])
 entries=[(None,e) for e in ROWS if e['split']=='val']
 for root in [R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()]:entries += [(root,dict(e,split='replication')) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
 for si,(root,e) in enumerate(entries):
  folder=CEM/e['split'];folder.mkdir(exist_ok=True);target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);ego=torch.from_numpy(b['ego'])[None].cuda();native=torch.from_numpy(b['native'])[None].cuda();anchor=torch.from_numpy(b['anchor'])[None].cuda();fulltr=torch.from_numpy(b['trajectories'])[None].cuda();cache={}
  h=vit.blocks[l].register_forward_pre_hook(lambda m,args:cache.update(x=args[0].detach().clone()))
  with torch.no_grad():clean_scene=enc(image,model.scene_embeds.repeat(1,1,1,1));et=model.hist_encoding(ego[:,-1])[:,None];native_clean=model._score_trajectories(native,clean_scene,et)[0]
  h.remove()
  def memory(x):
   for block in vit.blocks[l+1:]:x=block(x)
   x=enc.neck(vit.norm(x)[:,:prefix]);return x.reshape(1,-1,x.shape[-1])
  def importance(reference):
   tap={};h=vit.blocks[l].attn.qkv.register_forward_hook(lambda m,args,x:tap.update(qkv=x))
   try:
    x=cache['x'].detach().requires_grad_(True);scene=memory(vit.blocks[l](x));s=model._score_trajectories(reference,scene,et)[0];ids=s.topk(2).indices;q=tap['qkv'];g=torch.autograd.grad(s[ids[0]]-s[ids[1]],q)[0];dim=q.shape[-1]//3;imp=(q.detach()[:,start:,2*dim:]*g[:,start:,2*dim:]).abs().sum(-1);return imp
   finally:h.remove()
  ni=importance(native);bi=importance(fulltr);n=ni.shape[1];k=max(1,round(n*fraction));masks={}
  for name,imp in [('native',ni),('bank',bi)]:masks[name]=torch.zeros_like(imp).scatter_(1,imp.argsort(dim=1,descending=True,stable=True)[:,:k],1)
  masks['random']=torch.zeros_like(ni).scatter_(1,torch.rand(ni.shape,device='cuda',generator=torch.Generator(device='cuda').manual_seed(17)).argsort(dim=1)[:,:k],1);masks['all']=torch.ones_like(ni);scenes={'original_toad':clean_scene};scales={'original_toad':(1.,0.)}
  with torch.no_grad():
   for label,maskkey,calibrated in [('hybrid_original_risk','native',True),('hybrid_min_risk','native',True)]:
    mask=masks[maskkey]
    def edit(m,args,x):
     dim=x.shape[-1]//3;y=x.clone();y[:,start:,2*dim:]*=1+(alpha-1)*mask[:,:,None];return y
    h=vit.blocks[l].attn.qkv.register_forward_hook(edit)
    try:scene=memory(vit.blocks[l](cache['x']))
    finally:h.remove()
    scenes[label]=scene
    model._score_trajectories(native,clean_scene,et);original_risk=risk().clone();newscore=model._score_trajectories(native,scene,et);edited_risk=risk();quality=newscore-edited_risk;used_risk=torch.minimum(original_risk,edited_risk) if label=='hybrid_min_risk' else original_risk;native_new=(used_risk+quality)[0];scale=float(native_clean.std()/native_new.std().clamp_min(1e-6));offset=float(native_clean.mean()-scale*native_new.mean());assert np.isfinite([scale,offset]).all() and scale>0;scales[label]=(scale,offset)
   speed,past_a,past_omega=dcs._boundary_from_ego_status(ego,.5);out=dict(anchor=b['anchor'],original_toad_cached=b['toad'],native_mask=np.packbits(masks['native'].cpu().numpy().astype(bool),axis=1),bank_mask=np.packbits(masks['bank'].cpu().numpy().astype(bool),axis=1),mask_overlap=np.array(float(((masks['native']>0)&(masks['bank']>0)).sum()/((masks['native']>0)|(masks['bank']>0)).sum())))
   for method in methods:
    scene=scenes[method];scale,offset=scales[method]
    def score(tr):
     original=model._score_trajectories(tr,clean_scene,et)
     if method=='original_toad':return original
     original_risk=risk().clone();newscore=model._score_trajectories(tr,scene,et);edited_risk=risk();quality=newscore-edited_risk;used_risk=torch.minimum(original_risk,edited_risk) if method=='hybrid_min_risk' else original_risk;return (used_risk+quality)*scale+offset
    torch.manual_seed(CEM_SEED);torch.cuda.manual_seed_all(CEM_SEED);trace=[];cem,cs,_=cu.cem_optimize(score,native,speed,past_a,past_omega,init_traj=anchor,num_iterations=5,num_samples=64,num_elites=8,trace=trace);asc=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,past_a,past_omega,.5).squeeze(1);chosen=torch.where((cs>asc)[:,None,None],cem,anchor);out[method]=chosen[0].cpu().numpy();out[method+'_scale']=np.array([scale,offset]);out[method+'_cem']=cem[0].cpu().numpy()
    for gi,generation in enumerate(trace):
     for key,value in generation.items():
      if isinstance(value,torch.Tensor):out[f'{method}_gen{gi}_{key}']=value.cpu().numpy()
   out['baseline_trajectory_max_error']=np.array(float(abs(out['original_toad']-out['original_toad_cached']).max()));
   if CEM_SEED==2:assert out['baseline_trajectory_max_error']<1e-4,out['baseline_trajectory_max_error']
  tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(target);dump(CEM/'status.json',dict(scene=si+1,total=len(entries),split=e['split'],token=e['token']));print('FOLLOWUP_CEM_SCENE',si+1,len(entries),e['split'],flush=True)
 capture_handle.remove()
 dump(CEM/'TRAJECTORIES_DONE.json',dict(scenes=len(entries),methods=methods))
if __name__=='__main__':run()
