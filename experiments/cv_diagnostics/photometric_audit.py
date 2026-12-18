"""Precommitted frozen-model sensor sensitivity, reserved after final confirmation.
No fitting, selection or fresh labels. Old-scene geometry/labels held fixed;
synthetic photometric transforms diagnose sensitivity, not real-weather accuracy.
"""
from common import *
import argparse,calendar
from build_bank import load_model,image_input
from head_diagnosis import Head
from report import estimate
import torch.nn.functional as F
METHODS=['original_drivor']+[f'rep_{mode}_pair_s{seed}' for seed in [2,3,5] for mode in ['lora','lora_matching','lora_both']]
VARIANTS=['clean','brightness_.7','brightness_1.3','contrast_.7','contrast_1.3','gamma_.8','gamma_1.2','blur_3','blur_7']

def transform(image,name):
 if name=='clean':return image
 mean=image.new_tensor([.485,.456,.406])[None,None,:,None,None];std=image.new_tensor([.229,.224,.225])[None,None,:,None,None];rgb=image*std+mean;kind,value=name.split('_');value=float(value)
 if kind=='brightness':rgb=rgb*value
 elif kind=='contrast':rgb=(rgb-.5)*value+.5
 elif kind=='gamma':rgb=rgb.clamp(0,1).pow(value)
 elif kind=='blur':
  size=int(value);rgb=F.avg_pool2d(F.pad(rgb[0],(size//2,)*4,mode='reflect'),size,stride=1)[None]
 return (rgb.clamp(0,1)-mean)/std

@torch.inference_mode()
def run(smoke=False,wait_final=False):
 torch.set_num_threads(2);deadline=calendar.timegm(time.strptime('2026-12-09 13:23:10','%Y-%m-%d %H:%M:%S'));folder=R/('photometric_smoke' if smoke else 'photometric');folder.mkdir(exist_ok=True)
 if not smoke:dump(R/'configs/photometric_precommit.json',dict(methods=METHODS,variants=VARIANTS,checkpoints='Fixed source validation-regret checkpoint per predefined model; include only completed models',order='Old test, then old validation, then train',deadline_utc='2026-12-09T13:23:10Z',scope='Read-only frozen-model sensitivity after final confirmation, no fitting/tuning/selection from fresh outcomes',committed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 if wait_final:
  while not (R/'FINAL_STATUS.json').exists() and time.time()<deadline:time.sleep(15)
  if time.time()>=deadline:return
 model=load_model().eval();parameters=dict(model.named_parameters());entries={};methods=METHODS[:2] if smoke else METHODS
 for name in methods:
  if name=='original_drivor':entries[name]=None;continue
  if not (R/'metrics'/f'{name}.json').exists():continue
  ckpt=torch.load(R/'checkpoints'/f'{name}_regret.pt',map_location='cuda',weights_only=False);head=Head(128).cuda().eval();head.load_state_dict(ckpt['state']['head']);entries[name]=dict(adapted=ckpt['state']['adapted'],head=head)
 methods=list(entries);variants=['clean','brightness_.7'] if smoke else VARIANTS;rows=sorted(ROWS,key=lambda e:({'test':0,'val':1,'train':2}[e['split']],e['log'],e['index']));rows=rows[:1] if smoke else rows;allrecords=[];stop=False
 for n,e in enumerate(rows):
  if not smoke and time.time()>=deadline:break
  image,_,_=image_input(e);b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.where(np.isfinite(o['oracle']))[0];y=o['oracle'][keep];comp=o['components'][keep];src=b['sources'][keep];tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None];tt=torch.tensor(b['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32)[None];ee=torch.tensor(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None];scores=np.full((len(methods),len(variants),len(keep)),np.nan,np.float32)
  for mi,name in enumerate(methods):
   entry=entries[name];original={} if entry is None else {k:parameters[k].detach().clone() for k in entry['adapted']}
   try:
    if entry is not None:
     for k,v in entry['adapted'].items():parameters[k].copy_(v)
    for vi,variant in enumerate(variants):
     if not smoke and time.time()>=deadline:stop=True;break
     x=transform(image,variant)
     if entry is None:
      scene=model.image_backbone(x,model.scene_embeds.repeat(1,1,1,1));s=model._score_trajectories(tr,scene,model.hist_encoding(ego)[:,None])[0][keep]
     else:
      with torch.autocast('cuda',dtype=torch.bfloat16):
       scene=model.image_backbone(x.half().float().repeat(2,1,1,1,1),model.scene_embeds.repeat(2,1,1,1));features=model.scorer_attention(model.pos_embed(tr.repeat(2,1,1,1).flatten(-2)),scene)+model.hist_encoding(ego.repeat(2,1))[:,None];s=entry['head'](features[:,keep],tt.repeat(2,1,1),ee.repeat(2,1))[0,:,-1].float()
     scores[mi,vi]=s.cpu().numpy()
   finally:
    for k,v in original.items():parameters[k].copy_(v)
   if stop:break
  assert np.isfinite(scores[0,0]).all() or not smoke
  for mi,name in enumerate(methods):
   clean=scores[mi,0]
   if not np.isfinite(clean).all():continue
   cleanid=int(clean.argmax());cleanacc=pair_accuracy(clean,y,src);cleanregret=float(y.max()-y[cleanid])
   for vi,variant in enumerate(variants):
    s=scores[mi,vi]
    if not np.isfinite(s).all():continue
    chosen=int(s.argmax());allrecords.append(dict(token=e['token'],log=e['log'],split=e['split'],method=name,variant=variant,ooc=pair_accuracy(s,y,src),delta_ooc=pair_accuracy(s,y,src)-cleanacc,regret=float(y.max()-y[chosen]),delta_regret=float(y.max()-y[chosen])-cleanregret,zero=float(np.prod(comp[chosen,:4])==0),top1_changed=float(chosen!=cleanid)))
  target=folder/f"{e['token']}.npz";partial=target.with_suffix('.partial')
  with partial.open('wb') as f:np.savez_compressed(f,methods=np.array(methods),variants=np.array(variants),score=scores,labelled_ids=keep)
  partial.replace(target);dump(folder/'status.json',dict(completed_scenes=n+1,methods=methods,variants=variants,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),deadline_reached=stop));print('PHOTOMETRIC_AUDIT',n+1,e['token'],flush=True)
  if stop:break
 summary={}
 for split in ['val','test','train']:
  for name in methods:
   for variant in variants:
    take=[x for x in allrecords if x['split']==split and x['method']==name and x['variant']==variant]
    if take:summary[f'{split}/{name}/{variant}']={k:estimate([x[k] for x in take],[x['log'] for x in take]) for k in ['delta_ooc','delta_regret','zero','top1_changed']}
 result=dict(smoke=smoke,per_scene=allrecords,summary=summary,scope='Precommitted synthetic sensor response perturbations, old scenes only, frozen parameters. Each model compared against its recomputed clean input at its trained inference protocol: original float32 batch1; adapted FP16 pixels, bfloat16 computation, duplicate batch2 to match source kernel shape. Not real adverse-weather or physical-counterfactual correctness. Partial deadline coverage explicit by per-method sample counts. No fitting or tuning follows fresh results.');dump(folder/'summary.json',result)
 if not smoke:
  lines=['# Photometric sensitivity — frozen models',result['scope'],'','| Split / model / transform | N | Δ OOC (pp) | Δ regret (pp) | Top1 changed (%) |','|---|---:|---:|---:|---:|']
  for key,m in summary.items():
   if not key.startswith('test/') or key.endswith('/clean'):continue
   o=m['delta_ooc'];r=m['delta_regret'];t=m['top1_changed'];lines.append(f"| {key} | {o['n']} | {100*o['mean']:.2f} | {100*r['mean']:.2f} | {100*t['mean']:.2f} |")
  (R/'PHOTOMETRIC_SENSITIVITY.md').write_text('\n'.join(lines)+'\n')
 print('PHOTOMETRIC_SMOKE_PASSED' if smoke else 'PHOTOMETRIC_FINISHED',len(allrecords),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--wait-final',action='store_true');a=p.parse_args();run(a.smoke,a.wait_final)
