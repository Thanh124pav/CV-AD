"""Open independent confirmation ONLY after selecting configurations on old validation.
No tuning/retraining follows fresh results. Original and learned candidates identical.
"""
from common import *
import argparse,collections,copy
from head_diagnosis import Head,measure
from spatial_readout import Spatial
from build_bank import load_model,image_input,corridor_weights
import torch.nn.functional as F
from report import estimate

def validation_baselines():
 result={}
 for model in ['drivor','gtrs']:
  records=[]
  for e in ROWS:
   if e['split']!='val':continue
   b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.isfinite(o['oracle']);y=o['oracle'][keep];src=b['sources'][keep];s=b['baseline'][keep] if model=='drivor' else np.load(OLD/'cross_bank'/f"{e['token']}_gtrs.npz")['gtrs_score'][keep];native=src==('native' if model=='drivor' else 'gtrs_native_top64');mapped=np.where(native,'native','new');records.append(dict(ooc=pair_accuracy(s,y,mapped),native=pair_accuracy(s[native],y[native]),regret=float(y.max()-y[s.argmax()])))
  result[model]={k:float(np.nanmean([x[k] for x in records])) for k in ['ooc','native','regret']}
 return result

def select():
 baseline=validation_baselines();groups=collections.defaultdict(list)
 for pattern in ['dec_*.json','rep_*.json','spatial_*.json','summary_*.json','control_*.json','rehead_*.json']:
  for path in (R/'metrics').glob(pattern):
   if path.stem.endswith('_progress'):continue
   v=json.loads(path.read_text());c=v.get('config',{})
   if 'selections' not in v:continue
   if path.stem.startswith('dec_'):
    model=c['model'];full=4 if model=='drivor' else 3;family=f'{model}_'+('full_decoder' if c['depth']==full else 'intermediate_decoder')
   elif path.stem.startswith('rep_'):model='drivor';family='representation_'+c['mode']
   elif path.stem.startswith('spatial_'):model='drivor';family='spatial_'+c['mode']
   elif path.stem.startswith('summary_'):model='drivor';family='summary_'+c['model'].split('_')[-1]
   elif path.stem.startswith('rehead_'):model='drivor';family='refit_'+c['adapter_mode']
   else:model='drivor';family=c['model']
   for selection,rows in v['selections'].items():
    val=[x for x in rows if x['split']=='val'];m={k:float(np.nanmean([x[k] for x in val])) for k in ['ooc','native','regret']};base=baseline[model];gate=m['ooc']>=base['ooc']+.02 and m['native']>=base['native']-.01 and m['regret']<base['regret'];groups[family].append(dict(name=path.stem,selection=selection,config=c,val=m,gate=gate,model=model,family=family))
 chosen=[]
 for family,rows in groups.items():
  passed=[x for x in rows if x['gate']];chosen.append(min(passed or rows,key=lambda x:(x['val']['regret'],-x['val']['ooc'])))
 # Fixed maximum per family, one validation-selected model. Do not rank by fresh performance.
 dump(R/'configs/final_selected_models.json',dict(baselines=baseline,selected=chosen,selected_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),rule='Val regret; prefer full joint-gate pass; one representative per family. Fresh labels not accessed before writing this file.'))
 return chosen

def infer_frozen(entry,bank,keep,token,root,original):
 c=entry['config'];ckpt=torch.load(R/'checkpoints'/f"{entry['name']}_{entry['selection']}.pt",map_location='cuda',weights_only=False);tr=torch.tensor(bank['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32)[None];ego=torch.tensor(bank['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None]
 if entry['name'].startswith('spatial_'):
  head=Spatial(c.get('width',128)).cuda().eval();head.load_state_dict(ckpt['state_dict']);patch=torch.tensor(bank[f"patches_{c['depth']}"].reshape(1008,384),device='cuda',dtype=torch.float32)[None];corridor=corridor_weights(torch.tensor(bank['trajectories'][keep],device='cuda'),bank['ks'],bank['rts']).flatten(1)[None];return head(patch,tr,ego,c['mode'],corridor)[0][0,:,-1].cpu().numpy()
 head=Head(c['width']).cuda().eval();head.load_state_dict(ckpt['state_dict'])
 if entry['name'].startswith('control_'):
  comp=original['components'];x=torch.zeros((1,len(keep),256),device='cuda');keys=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_progress','time_to_collision_within_bound','comfort']
  if c['model']!='trajectory_only':x[0,:,:6]=torch.stack([comp[k][keep] for k in keys],-1)
  if c['model']=='components_only':tr=torch.zeros_like(tr);ego=torch.zeros_like(ego)
 elif entry['name'].startswith('summary_'):x=original['summary'][int(c['model'].split('_')[-1])][c['depth']-1][keep][None]
 else:
  path=root/'cross_bank'/f"{token}_{'drivor_depth' if c['model']=='drivor' else 'gtrs_visual_depth'}.npz";features=np.load(path);x=torch.tensor(features[f"features_{c['depth']}"][keep],device='cuda',dtype=torch.float32)[None]
 return head(x,tr,ego)[0,:,-1].cpu().numpy()

@torch.inference_mode()
def infer_rehead(entry,bank,keep,image,tr,et,model):
 c=entry['config'];ckpt=torch.load(R/'checkpoints'/f"{entry['name']}_{entry['selection']}.pt",map_location='cuda',weights_only=False);source=torch.load(R/'checkpoints'/f"{c['model']}_regret.pt",map_location='cuda',weights_only=False);head=Head(c['width']).cuda().eval();head.load_state_dict(ckpt['state_dict']);parameters=dict(model.named_parameters());adapted=source['state']['adapted'];original={k:parameters[k].detach().clone() for k in adapted}
 try:
  for k,v in adapted.items():parameters[k].copy_(v)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   memory=model.image_backbone(image.half().float().repeat(2,1,1,1,1),model.scene_embeds.repeat(2,1,1,1));raw_ego=torch.tensor(bank['ego'][-1],device='cuda',dtype=torch.float32)[None].repeat(2,1);adapted_et=model.hist_encoding(raw_ego)[:,None];features=(model.scorer_attention(model.pos_embed(tr.repeat(2,1,1,1).flatten(-2)),memory)+adapted_et)[0:1,keep].float()
  tt=torch.tensor(bank['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32)[None];ee=torch.tensor(bank['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None]
  return head(features,tt,ee)[0,:,-1].cpu().numpy()
 finally:
  for k,v in original.items():parameters[k].copy_(v)

@torch.inference_mode()
def confirm():
 torch.set_num_threads(4);chosen=select();roots=[R/name for name in ['fresh','fresh_expanded'] if (R/name/'oracle_complete.json').exists()]
 if not roots:dump(R/'FINAL_CONFIRMATION.json',dict(status='blocked',reason='No complete independent confirmation oracles'));return
 rows=[]
 for root in roots:
  for e in json.loads((root/'data/manifest.json').read_text())['scenes']:rows.append((root,e))
 model=load_model();captured={};vit=model.image_backbone.model.lora_vit;handles=[]
 for d in [3,6,9,12]:
  def hook(m,inp,out,d=d):captured[d]=out[:,:16].detach().clone()
  handles.append(vit.blocks[d-1].register_forward_hook(hook))
 comp={}
 def comp_hook(m,inp,out):comp.update({k:v[0].detach() for k,v in out[0].items()})
 handle=model.scorer.register_forward_hook(comp_hook);results=[];predroot=R/'confirmation_predictions';predroot.mkdir(exist_ok=True)
 for n,(root,e) in enumerate(rows):
  token=e['token'];bank=np.load(root/'candidate_bank'/f'{token}.npz');oracle=np.load(root/'oracle'/f'{token}.npz');keep=oracle['labelled_indices'];y=oracle['oracle'];components=oracle['components'];src=bank['sources'][keep];tr=torch.tensor(bank['trajectories'],device='cuda')[None];image,_,_=image_input(e);egoraw=torch.tensor(bank['ego'][-1],device='cuda')[None];et=model.hist_encoding(egoraw)[:,None];scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));base=model._score_trajectories(tr,scene,et)[0];original=dict(scene=scene,components=comp.copy(),summary={})
  # Build actual summary-path frozen features only once per new scene.
  for d in [3,6,9,12]:
   memory=model.image_backbone.neck(vit.norm(captured[d])).reshape(1,64,-1);x=model.pos_embed(tr.flatten(-2));features=[]
   for layer in model.scorer_attention.layers:x=layer(x,memory);features.append((x+et)[0].float())
   original['summary'][d]=features
  all_scores={'original_drivor':base[keep].cpu().numpy(),'original_gtrs':np.load(root/'cross_bank'/f'{token}_gtrs.npz')['gtrs_score'][keep]}
  riskconfig=R/'configs/risk_cem_selected.json'
  if riskconfig.exists():
   strength=json.loads(riskconfig.read_text())['strength'];risk=sum(w*F.logsigmoid(original['components'][k][keep]) for w,k in [(10,'no_at_fault_collisions'),(13,'drivable_area_compliance'),(6,'driving_direction_compliance')]);all_scores['risk_attenuation_validation_selected']=(base[keep]+(strength-1)*risk).cpu().numpy()
  for entry in chosen:
   c=entry['config'];name=entry['name']+'_'+entry['selection']
   if name.startswith('rep_'):
    ckpt=torch.load(R/'checkpoints'/f'{name}.pt',map_location='cuda',weights_only=False);state=ckpt['state'];head=Head(128).cuda().eval();head.load_state_dict(state['head']);parameters=dict(model.named_parameters());old={k:parameters[k].detach().clone() for k in state['adapted']}
    try:
     for k,v in state['adapted'].items():parameters[k].copy_(v)
     with torch.autocast('cuda',dtype=torch.bfloat16):
      memory=model.image_backbone(image.half().float().repeat(2,1,1,1,1),model.scene_embeds.repeat(2,1,1,1));adapted_et=model.hist_encoding(egoraw.repeat(2,1))[:,None];x=model.scorer_attention(model.pos_embed(tr.repeat(2,1,1,1).flatten(-2)),memory)+adapted_et;tt=torch.tensor(bank['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32)[None];ee=torch.tensor(bank['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None];s=head(x[:,keep],tt.repeat(2,1,1),ee.repeat(2,1))[0,:,-1].float().cpu().numpy()
    finally:
     for k,v in old.items():parameters[k].copy_(v)
    all_scores[name]=s
   elif name.startswith('rehead_'):all_scores[name]=infer_rehead(entry,bank,keep,image,tr,et,model)
   else:all_scores[name]=infer_frozen(entry,bank,keep,token,root,original)
  for name,s in all_scores.items():
   native=src==('gtrs_native_top64' if name=='original_gtrs' or name.startswith('dec_gtrs') else 'native');mapped=np.where(native,'native','new');selected=int(s.argmax());results.append(dict(token=token,log=e['log'],method=name,ooc=pair_accuracy(s,y,mapped),native=pair_accuracy(s[native],y[native]),regret=float(y.max()-y[selected]),zero=float(np.prod(components[selected,:4])==0),selected_pdms=float(y[selected])))
  np.savez_compressed(predroot/f'{token}.npz',oracle=y,labelled_indices=keep,**all_scores);print('CONFIRMATION',n+1,token,'methods',len(all_scores),flush=True)
 handle.remove()
 for h in handles:h.remove()
 summary={};paired={}
 for name in sorted({x['method'] for x in results}):
  take=[x for x in results if x['method']==name];summary[name]={k:estimate([x[k] for x in take],[x['log'] for x in take]) for k in ['ooc','native','regret','zero','selected_pdms']};baseline='original_gtrs' if name.startswith('dec_gtrs') else 'original_drivor';lookup={x['token']:x for x in results if x['method']==baseline};paired[name]={k:estimate([x[k]-lookup[x['token']][k] for x in take],[x['log'] for x in take]) for k in ['ooc','native','regret','zero']}
 downstream=[]
 for root,e in rows:
  p=root/'risk_cem'/f"{e['token']}_oracle.npz"
  if not p.exists():continue
  z=np.load(p)
  for i,method in enumerate(z['methods']):downstream.append(dict(token=e['token'],log=e['log'],method=str(method),pdms=float(z['oracle'][i]),zero=float(np.prod(z['components'][i,:4])==0)))
 downstream_summary={}
 for method in sorted({x['method'] for x in downstream}):
  take=[x for x in downstream if x['method']==method];lookup={x['token']:x for x in downstream if x['method']=='original_toad'};downstream_summary[method]=dict(pdms=estimate([x['pdms'] for x in take],[x['log'] for x in take]),zero=estimate([x['zero'] for x in take],[x['log'] for x in take]),delta_vs_original_toad=estimate([x['pdms']-lookup[x['token']]['pdms'] for x in take],[x['log'] for x in take]))
 dump(R/'FINAL_DOWNSTREAM.json',dict(per_scene=downstream,summary=downstream_summary,scope='Canonical fresh-log CEM; raw single-stage PDMS. Scale controls isolate comfort cost ratio. No tuning after opening.'))
 dump(R/'FINAL_CONFIRMATION.json',dict(status='completed',scenes=len(rows),logs=len({e['log'] for root,e in rows}),selected=chosen,per_scene=results,summary=summary,paired=paired,scope='Independent navtrain logs; held out for our fitted methods, pretrained overlap still possible. Raw single-stage PDMS, not EPDMS. No fresh-result tuning.'))
 lines=['# Xác nhận trên log mới',f"Scenes={len(rows)}, logs={len({e['log'] for root,e in rows})}. Model selection chỉ dùng validation cũ; không fit/tune bằng các nhãn này.",'','| Method | OOC % | Regret (PDMS points) | Zero multiplier % |','|---|---:|---:|---:|']
 for name,v in summary.items():lines.append(f"| {name} | {100*v['ooc']['mean']:.2f} | {100*v['regret']['mean']:.2f} | {100*v['zero']['mean']:.2f} |")
 lines+=['','## CEM downstream (fresh logs)','| Method | Raw single-stage PDMS x100 | Delta vs original TOAD |','|---|---:|---:|']
 for method,v in downstream_summary.items():lines.append(f"| {method} | {100*v['pdms']['mean']:.2f} | {100*v['delta_vs_original_toad']['mean']:.2f} |")
 lines+=['','Paired scene/log confidence intervals and val gates are in FINAL_CONFIRMATION.json. A descriptive bank-ranking result alone is not a CEM/online success.'];(R/'CONFIRMATION.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':confirm()
