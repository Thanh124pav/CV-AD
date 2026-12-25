"""Do auxiliary CV losses improve raw appearance features or just their projector?
Watch completed pair-objective LoRA runs; evaluate fixed val-selected regret weights.
Uses old split/GT ROI correspondence only, no fresh confirmation labels.
"""
from common import *
import collections,copy
import torch.nn.functional as F
from representation_training import Auxiliary
from build_bank import load_model,image_input
from report import estimate
from sklearn.metrics import balanced_accuracy_score

def matching(features,cache):
 records=[]
 for e in ROWS:
  later=sorted([g for g in ROWS if g['log']==e['log'] and g['index']>e['index']],key=lambda g:g['index'])
  pairs=[(e,'cross_view')]+([(later[0],'temporal')] if later and later[0]['index']-e['index']<=24 else [])
  for g,mode in pairs:
   za,zb=cache[e['token']],cache[g['token']];oa,ob=za['objects'],zb['objects']
   if not len(oa) or not len(ob):continue
   a=features[e['token']];b=features[g['token']];a=a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8);b=b/np.maximum(np.linalg.norm(b,axis=-1,keepdims=True),1e-8);sim=a@b.T;ta=za['tracks'][oa[:,0].astype(int)];tb=zb['tracks'][ob[:,0].astype(int)];ca=za['names'][oa[:,0].astype(int)];cb=zb['names'][ob[:,0].astype(int)];valid=oa[:,1,None]!=ob[None,:,1] if mode=='cross_view' else oa[:,1,None]==ob[None,:,1];pos=(ta[:,None]==tb[None,:])&(ta[:,None]!='')&valid
   for gallery in ['all','same_class']:
    allowed=valid&((ca[:,None]==cb[None,:]) if gallery=='same_class' else True);values=[]
    for qi in range(len(oa)):
     p=pos[qi]&allowed[qi];n=~pos[qi]&allowed[qi]
     if not p.any() or not n.any():continue
     chosen=np.argmax(np.where(allowed[qi],sim[qi],-np.inf));values.append(float(pos[qi,chosen]))
    if values:records.append(dict(token=e['token'],log=e['log'],split=e['split'],mode=mode,gallery=gallery,accuracy=float(np.mean(values)),queries=len(values)))
 summary={}
 for split in ['val','test']:
  for mode in ['cross_view','temporal']:
   for gallery in ['all','same_class']:
    rows=[x for x in records if x['split']==split and x['mode']==mode and x['gallery']==gallery];summary[f'{split}/{mode}/{gallery}']=estimate([x['accuracy'] for x in rows],[x['log'] for x in rows])
 return dict(summary=summary,per_scene=records)

@torch.inference_mode()
def run():
 torch.set_num_threads(2);cache={e['token']:dict(np.load(R/'objects'/f"{e['token']}.npz")) for e in ROWS};baseline={t:z['roi_12'].astype('float32') for t,z in cache.items()};base=matching(baseline,cache);dump(R/'metrics/adapted_cv_baseline.json',base);model=None;deadline=float(os.environ['CV_DEADLINE'])-1200
 while time.time()<deadline:
  pending=[]
  for path in sorted((R/'metrics').glob('rep_*.json')):
   if path.stem.endswith('_progress') or (R/'metrics'/f'adapted_cv_{path.stem}.json').exists():continue
   c=json.loads(path.read_text()).get('config',{})
   if c.get('mode') in ['lora','lora_semantic','lora_matching','lora_both'] and c.get('objective')=='pair' and c.get('seed') in [2,3,5] and c.get('lr')==3e-5 and c.get('aux_weight')==.2:pending.append((path,c))
  if not pending:time.sleep(30);continue
  if model is None:
   model=load_model().eval();vit=model.image_backbone.model.lora_vit;patchstart=16+vit.num_prefix_tokens;gh,gw=vit.patch_embed.grid_size;captured={}
   def tap(m,inp,out):
    p=F.layer_norm(out,(out.shape[-1],))[:,patchstart:].reshape(-1,gh,gw,384).permute(0,3,1,2);captured['patch']=F.adaptive_avg_pool2d(p,(12,21)).flatten(2).transpose(1,2).reshape(1008,384)
   handle=vit.blocks[-1].register_forward_hook(tap)
   # Verify new ROI extraction matches cached frozen baseline before adaptations.
   e=next(e for e in ROWS if len(cache[e['token']]['objects']));image,_,_=image_input(e);model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1))
   def pool(e):
    z=cache[e['token']];patch=captured['patch'].reshape(4,12,21,384);features=[]
    for row in z['objects']:
     x0,y0=np.maximum(np.floor(row[2:4]/[1148,672]*[21,12]).astype(int),0);x1,y1=np.minimum(np.ceil(row[4:6]/[1148,672]*[21,12]).astype(int),[21,12]);features.append(patch[int(row[1]),y0:y1,x0:x1].mean((0,1)))
    return torch.stack(features) if features else torch.empty((0,384),device='cuda')
   error=float((pool(e)-torch.tensor(baseline[e['token']],device='cuda')).abs().mean());assert error<.005,('ROI extraction mismatch',error);print('ROI_BASELINE_AUDIT',error,flush=True)
  parameters=dict(model.named_parameters())
  for path,c in pending:
   if time.time()>=deadline:break
   name=path.stem;ckpt=torch.load(R/'checkpoints'/f'{name}_regret.pt',map_location='cuda',weights_only=False);state=ckpt['state'];original={n:parameters[n].detach().clone() for n in state['adapted']};aux=Auxiliary().cuda().eval();aux.load_state_dict(state['aux']);raw={};projected={};semantic=[];truth=[];metadata=[]
   try:
    for n,v in state['adapted'].items():parameters[n].copy_(v)
    for i,e in enumerate(ROWS):
     image,_,_=image_input(e);model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));f=pool(e);raw[e['token']]=f.float().cpu().numpy();projected[e['token']]=aux.match(f).float().cpu().numpy();z=cache[e['token']];o=z['objects'];pred=aux.semantic(f).cpu().numpy()
     for j,row in enumerate(o):
      cls=str(z['names'][int(row[0])]);classes=['vehicle','pedestrian','bicycle','generic_object','traffic_cone','barrier','czone_sign']
      if np.prod(row[4:6]-row[2:4])<256 or row[6]>100 or cls not in classes:continue
      semantic.append(pred[j]);truth.append([classes.index(cls),row[6],row[7]]);metadata.append(e)
     if i%25==0:print('ADAPTED_CV',name,i+1,flush=True)
    result=dict(config=c,selection='regret',raw=matching(raw,cache),scope='Old splits exploratory. GT box/track assisted sparse correspondence, not end-to-end tracking. Aux projection may improve separately from raw representation.')
    for feature_kind,match_result in [('raw',result['raw'])]:
     paired=[]
     lookup={(x['token'],x['mode'],x['gallery']):x for x in base['per_scene']}
     for x in match_result['per_scene']:
      k=(x['token'],x['mode'],x['gallery']);paired.append(dict(**x,delta=x['accuracy']-lookup[k]['accuracy']))
     result[feature_kind]['paired_vs_frozen']={key:estimate([x['delta'] for x in paired if f"{x['split']}/{x['mode']}/{x['gallery']}"==key],[x['log'] for x in paired if f"{x['split']}/{x['mode']}/{x['gallery']}"==key]) for key in base['summary']}
    if c['mode'] in ['lora_matching','lora_both']:result['learned_projector']=matching(projected,cache)
    if c['mode'] in ['lora_semantic','lora_both']:
     p=np.asarray(semantic);y=np.asarray(truth);result['trained_aux_semantic']={}
     for split in ['val','test']:
      ids=np.array([i for i,e in enumerate(metadata) if e['split']==split]);result['trained_aux_semantic'][split]=dict(roi_n=len(ids),balanced_accuracy=float(balanced_accuracy_score(y[ids,0],p[ids,:7].argmax(-1))),distance_mae=float(abs(np.expm1(np.clip(p[ids,7]*4,0,7))-y[ids,1]).mean()),speed_mae=float(abs(np.expm1(np.clip(p[ids,8]*3,0,5))-y[ids,2]).mean()))
    dump(R/'metrics'/f'adapted_cv_{name}.json',result);np.savez_compressed(R/'metrics'/f'adapted_cv_{name}_roi.npz',**raw);print('ADAPTED_CV_COMPLETE',name,flush=True)
   finally:
    for n,v in original.items():parameters[n].copy_(v)
 if model is not None:handle.remove()
if __name__=='__main__':run()
