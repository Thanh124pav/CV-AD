"""Frozen-scorer patch removal: preregistered doses, positional tokens retained.
Geometry exclusion is a proxy; attribution is pair-specific retrospective diagnostic.
"""
from common import *
from build_bank import load_model,image_input,corridor_weights
import torch.nn.functional as F
import argparse,calendar
OUT=R/'noncritical_tokens'; OUT.mkdir(exist_ok=True)

def summarize():
 groups={}
 for path in sorted(OUT.glob('*.npz')):
  z=np.load(path); t=path.stem; b=np.load(OLD/'candidate_bank'/f'{t}.npz'); o=np.load(OLD/'metrics'/f'{t}_oracle.npz'); ids=np.flatnonzero(np.isfinite(o['oracle'])); y=o['oracle'][ids]; src=b['sources'][ids]; base=z['clean'][ids]; valid=np.prod(o['components'][ids,:4],axis=1)==1
  subsets={'all':np.ones(len(ids),bool),'ooc':~np.isin(src,['native','gtrs_native_top64']),'valid':valid,'valid_ooc':valid&~np.isin(src,['native','gtrs_native_top64'])}
  for key in z.files:
   if not key.startswith(('drop_','rgb_','noop','final_')):continue
   s=z[key][ids]; row={'top1_flip':float(s.argmax()!=base.argmax()),'regret_delta':float(y[base.argmax()]-y[s.argmax()]),'max_score_delta':float(abs(s-base).max())}
   for name,m in subsets.items():
    row[name+'_pair_acc_delta']=pair_accuracy(s[m],y[m])-pair_accuracy(base[m],y[m]); row[name+'_pair_flip']=pair_accuracy(s[m],base[m])
   groups.setdefault(key,[]).append((t,row))
 result={'scenes':len(list(OUT.glob('*.npz'))),'definitions':{'ooc':'73 shared OOC, excludes both native sets','pair_flip':'1 - agreement with clean ordering (ties half)','regret_delta':'oracle(clean selected) - oracle(edited selected), positive is worse','critical':'pair-specific absolute IG, retrospective; not global task truth','geometry':'outside projected all-candidate corridors AND every GT object box, dilated 1 cell at original 12x21 resolution'},'variants':{}}
 for key,rows in groups.items():
  result['variants'][key]={'n':len(rows),'mean':{m:float(np.nanmean([r[m] for _,r in rows])) for m in rows[0][1]}}
  for m in list(result['variants'][key]['mean']):
   if m.endswith('_pair_flip'): result['variants'][key]['mean'][m]=1-result['variants'][key]['mean'][m]
 dump(R/'metrics/noncritical_tokens.json',result)
 lines=['# Frozen DrivoR patch-removal experiment',f"Completed scenes: {result['scenes']}",'Attribution is retrospective pair-specific. Geometry exclusion is a non-critical proxy. All 577 scores use fixed trajectory context. Metrics average scenes; positive regret delta is worse.','Variant | N | top1 flip % | regret delta | all accuracy delta pp | OOC accuracy delta pp | OOC order flip %','---|---:|---:|---:|---:|---:|---:']
 for key,v in sorted(result['variants'].items()):
  m=v['mean'];lines.append(f"{key} | {v['n']} | {100*m['top1_flip']:.2f} | {m['regret_delta']:.4f} | {100*m['all_pair_acc_delta']:.2f} | {100*m['ooc_pair_acc_delta']:.2f} | {100*m['ooc_pair_flip']:.2f}")
 (R/'NONCRITICAL_TOKENS.md').write_text('\n'.join(lines)+'\n')

@torch.inference_mode()
def run(a):
 torch.set_num_threads(3);model=load_model();vit=model.image_backbone.model.lora_vit;gh,gw=vit.patch_embed.grid_size;n=gh*gw;start=16+vit.num_prefix_tokens
 config=dict(doses=[.1,.25,.5],depths=[0,6,11],random_seeds=[17,29,43],grid=[gh,gw],prefix_kept=start,deadline='2026-12-09 12:55 UTC',image_control='zero normalized RGB == ImageNet mean',scope='old exploratory test then old validation, no new confirmation outcomes')
 dump(R/'configs/noncritical_tokens.json',config)
 rows=[e for e in ROWS if e['split']=='test'];logs=sorted(set(e['log'] for e in rows)); rows=[x for i in range(max(sum(e['log']==l for e in rows) for l in logs)) for l in logs for x in [next((e for j,e in enumerate([r for r in rows if r['log']==l]) if j==i),None)] if x is not None]+[e for e in ROWS if e['split']=='val']
 if a.limit:rows=rows[:a.limit]
 deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'))
 for si,e in enumerate(rows):
  target=OUT/f"{e['token']}.npz"
  if target.exists():continue
  if time.time()>deadline:break
  tic=time.time();b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");ob=np.load(R/'objects'/f"{e['token']}.npz");image,ks,rts=image_input(e);tr=torch.from_numpy(b['trajectories'])[None].cuda();et=model.hist_encoding(torch.from_numpy(b['ego'][-1])[None].cuda())[:,None]
  def score(img=image):
   scene=model.image_backbone(img,model.scene_embeds.repeat(1,1,1,1));return model._score_trajectories(tr,scene,et)[0].float().cpu().numpy()
  clean=score();assert np.max(abs(clean-b['baseline']))<2e-4
  out={'clean':clean};geoc=corridor_weights(tr[0],ks,rts).amax(0)
  for box in ob['objects']:
   c=int(box[1]);x1,y1,x2,y2=box[2:6];x1=max(0,int(x1/1148*21));x2=min(21,int(np.ceil(x2/1148*21)));y1=max(0,int(y1/672*12));y2=min(12,int(np.ceil(y2/672*12)))
   if 0<=c<4 and x2>x1 and y2>y1:geoc[c,y1:y2,x1:x2]=1
  protected=F.max_pool2d(geoc[:,None],3,1,1);protected=F.interpolate(protected,(gh,gw),mode='nearest')[:,0].flatten(1).bool().cpu().numpy();out['protected_fraction']=protected.mean(1)
  at=np.load(R/'attribution'/f"{e['token']}.npz");importance=None
  if 'pair_ids' in at:out['ig_pair_ids']=at['pair_ids'];out['ig_oracle_pair_margin']=at['oracle_pair_margin']
  if 'wrong_valid_completeness' in at and bool(at['wrong_valid_completeness']):importance=F.interpolate(torch.from_numpy(at['wrong_attribution']).float()[:,None],(gh,gw),mode='nearest')[:,0].flatten(1).numpy()
  def remove(mask,depth):
   keep=np.stack([np.flatnonzero(~m) for m in mask]);idx=torch.from_numpy(np.concatenate([np.tile(np.arange(start),(4,1)),keep+start],1)).cuda()
   def hook(module,args):
    x=args[0];assert x.shape[1]==start+n;return (x.gather(1,idx[:,:,None].expand(-1,-1,x.shape[-1])),)+args[1:]
   handle=vit.blocks[depth].register_forward_pre_hook(hook)
   try:return score()
   finally:handle.remove()
  out['noop_drop']=remove(np.zeros((4,n),bool),0);assert np.max(abs(out['noop_drop']-clean))<2e-4
  def last_hook(module,args,x):
   x=x.clone();x[:,start:]=0;return x
  handle=vit.blocks[-1].register_forward_hook(last_hook)
  try:out['final_patch_zero']=score()
  finally:handle.remove()
  assert np.max(abs(out['final_patch_zero']-clean))<2e-4
  for fraction in config['doses']:
   k=int(round(n*fraction));masks={}
   if ((~protected).sum(1)>=k).all():
    mask=np.zeros((4,n),bool);rng=np.random.default_rng(73)
    for c in range(4):mask[c,rng.choice(np.flatnonzero(~protected[c]),k,replace=False)]=True
    masks['geometry_outside']=mask
   if importance is not None:
    for name,order in [('low_ig',np.argsort(importance,axis=1,kind='stable')),('high_ig',np.argsort(-importance,axis=1,kind='stable'))]:
     mask=np.zeros((4,n),bool);np.put_along_axis(mask,order[:,:k],True,axis=1);masks[name]=mask
    mask=masks['low_ig'].reshape(4,gh,gw);rng=np.random.default_rng(91);control=np.stack([np.stack([rng.permutation(row) for row in cam]) for cam in mask]);masks['row_matched_low_ig']=control.reshape(4,n)
   for seed in config['random_seeds']:
    rng=np.random.default_rng(seed);mask=np.zeros((4,n),bool)
    for c in range(4):mask[c,rng.choice(n,k,replace=False)]=True
    masks[f'random{seed}']=mask
   for kind,mask in masks.items():
    tag=f'{kind}_{int(fraction*100)}';out['mask_'+tag]=np.packbits(mask,axis=1)
    for depth in config['depths']:out[f'drop_d{depth}_'+tag]=remove(mask,depth)
    if fraction in [.25,.5]:
     pixel=F.interpolate(torch.from_numpy(mask.reshape(4,gh,gw))[:,None].float().cuda(),(672,1148),mode='nearest').bool();edited=image.clone();edited[0].masked_fill_(pixel,0);out['rgb_'+tag]=score(edited)
   print('DOSE_DONE',si,e['token'],fraction,flush=True)
  np.savez_compressed(target,**out);summarize();print('SCENE_DONE',si,e['token'],'seconds',round(time.time()-tic,1),flush=True)
 summarize()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);p.add_argument('--report',action='store_true');a=p.parse_args();summarize() if a.report else run(a)
