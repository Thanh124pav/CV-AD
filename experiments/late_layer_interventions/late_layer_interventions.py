"""Separate frozen-weight recurrence and patch amplification; val-only selection."""
from common import *
from build_bank import load_model,image_input
import math
OUT=R/'late_layer_interventions';OUT.mkdir(exist_ok=True)

def metrics(scores,e):
 b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");ids=np.flatnonzero(np.isfinite(o['oracle']));y=o['oracle'][ids];s=scores[ids];src=b['sources'][ids];valid=np.prod(o['components'][ids,:4],axis=1)==1;oo=~np.isin(src,['native','gtrs_native_top64'])
 return dict(ooc=pair_accuracy(s[oo],y[oo]),quality=pair_accuracy(s[oo&valid],y[oo&valid]),native=pair_accuracy(s[~oo],y[~oo]),regret=float(y.max()-y[s.argmax()]))

def report(final=False):
 records=[]
 for e in ROWS:
  p=OUT/f"{e['token']}.npz"
  if e['split'] not in ['val','test'] or not p.exists():continue
  with np.load(p) as z:
   for key in z.files:
    if key=='clean' or key.startswith(('repeat_','gain_')):records.append(dict(token=e['token'],log=e['log'],split=e['split'],method=key,**metrics(z[key],e)))
 groups={}
 for split in ['val','test']:
  for method in sorted({r['method'] for r in records}):
   rows=[r for r in records if r['split']==split and r['method']==method]
   if rows:groups[f'{split}/{method}']=dict(n=len(rows),**{m:float(np.nanmean([r[m] for r in rows])) for m in ['ooc','quality','native','regret']})
 dump(OUT/'metrics.json',dict(records=records,summary=groups))
 if not (OUT/'selection.json').exists():
  if sum(e['split']=='val' and (OUT/f"{e['token']}.npz").exists() for e in ROWS)==sum(e['split']=='val' for e in ROWS):
   chosen={}
   for arm,prefix in [('recurrence','repeat_'),('amplification','gain_critical_')]:
    candidates=[(k,v) for k,v in groups.items() if k.startswith('val/'+prefix)]
    chosen[arm]=max(candidates,key=lambda kv:(kv[1]['quality'],-kv[1]['regret']))[0].split('/',1)[1]
   dump(OUT/'selection.json',dict(selected=chosen,criterion='validation valid-only OOC pair accuracy, tie-break lower top1 regret',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 lines=['# Separate late-layer recurrence and patch amplification',f'Completed scenes: {len(set(r["token"] for r in records))}. Frozen original DrivoR weights; fixed577-candidate context. No recurrence+gain combinations.','Method | split | scenes | OOC % | valid-only OOC % | regret','---|---|---:|---:|---:|---:']
 for k,v in groups.items():
  split,method=k.split('/',1);lines.append(f'{method} | {split} | {v["n"]} | {100*v["ooc"]:.2f} | {100*v["quality"]:.2f} | {v["regret"]:.4f}')
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 if final:
  selection=json.loads((OUT/'selection.json').read_text())['selected'];paired={}
  for arm,method in selection.items():
   references=['clean']
   if arm=='amplification':references += [method.replace('gain_critical_','gain_random17_'),method.replace('gain_critical_','gain_random29_'),method.replace('gain_critical_','gain_all_').rsplit('_p',1)[0]]
   for ref in references:
    base={r['token']:r for r in records if r['split']=='test' and r['method']==ref};rows=[r for r in records if r['split']=='test' and r['method']==method and r['token'] in base];stats={}
    for metric in ['ooc','quality','native','regret']:
     vals=[(r['log'],r[metric]-base[r['token']][metric]) for r in rows if np.isfinite(r[metric]) and np.isfinite(base[r['token']][metric])];logs=sorted({l for l,v in vals})
     if not logs:continue
     sums=np.array([sum(v for l,v in vals if l==log) for log in logs]);counts=np.array([sum(l==log for l,v in vals) for log in logs]);draw=np.random.default_rng(813).integers(len(logs),size=(4000,len(logs)));boot=sums[draw].sum(1)/counts[draw].sum(1);stats[metric]=dict(delta=float(np.mean([v for l,v in vals])),ci95=np.percentile(boot,[2.5,97.5]).tolist(),scenes=len(vals),logs=len(logs))
    paired[arm+'_vs_'+ref]=stats
  dump(OUT/'SELECTED_TEST_PAIRED.json',paired)
  dump(OUT/'DONE.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scenes=len(set(r['token'] for r in records))))

def main():
 torch.set_num_threads(4);torch.manual_seed(73);model=load_model().eval();model.requires_grad_(False);enc=model.image_backbone;vit=enc.model.lora_vit;N=len(vit.blocks);layers=list(range(N-math.ceil(N/3),N));start=enc.num_prefix_tokens+vit.num_prefix_tokens
 assert not enc.focus_front_cam and not enc.use_feature_pooling
 config=dict(layers_one_based=[l+1 for l in layers],recurrence='x_l=block_l(x_l), entire token sequence exactly once extra; then l+1',amplification='x_l[critical_patch] *= alpha, prefix tokens unchanged; no repeat',alphas=[1.25,1.5,2.0],fractions=[.1,.25,.5],importance='abs(x * gradient of clean top1 minus runner-up score), sum channels, rank per camera; current observations/predictions only',controls=['matched random patches seeds17,29','all patches same alpha'],selection='validation only, then fixed test',scope='Original DrivoR; no claim about every scorer; old dev test already used in prior studies')
 dump(OUT/'protocol.json',config);rows=[e for split in ['val','test'] for e in ROWS if e['split']==split]
 for i,e in enumerate(rows):
  target=OUT/f"{e['token']}.npz"
  if target.exists():continue
  tic=time.time();b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);tr=torch.from_numpy(b['trajectories'])[None].cuda();ego=torch.from_numpy(b['ego'][-1])[None].cuda()
  with torch.no_grad():et=model.hist_encoding(ego)[:,None]
  taps={};handles=[vit.blocks[l].register_forward_hook(lambda m,a,x,l=l:taps.__setitem__(l,x.detach().clone())) for l in layers]
  with torch.no_grad():scene=enc(image,model.scene_embeds.repeat(1,1,1,1));clean=model._score_trajectories(tr,scene,et)[0]
  for h in handles:h.remove()
  err=float((clean-torch.from_numpy(b['baseline']).cuda()).abs().max());assert err<2e-4,err
  def suffix(x,l):
   for block in vit.blocks[l+1:]:x=block(x)
   x=vit.norm(x);x=enc.neck(x[:,:enc.num_prefix_tokens]);return x.reshape(1,-1,x.shape[-1])
  def score(x,l):return model._score_trajectories(tr,suffix(x,l),et)[0]
  out=dict(clean=clean.cpu().numpy(),baseline_max_error=np.array(err));top=clean.topk(2).indices
  for l in layers:
   x=taps[l].detach().requires_grad_(True);s=score(x,l);grad=torch.autograd.grad(s[top[0]]-s[top[1]],x)[0];imp=(x.detach()[:,start:]*grad[:,start:]).abs().sum(-1);out[f'importance_l{l+1}']=imp.cpu().numpy();del s,grad,x
   with torch.no_grad():
    replay=score(taps[l],l);assert float((replay-clean).abs().max())<2e-4
    out[f'repeat_l{l+1}']=score(vit.blocks[l](taps[l]),l).cpu().numpy()
    order=imp.argsort(dim=1,descending=True,stable=True);n=imp.shape[1]
    for alpha in config['alphas']:
     for fraction in config['fractions']:
      k=max(1,round(n*fraction));critical=torch.zeros_like(imp,dtype=torch.bool).scatter_(1,order[:,:k],True)
      masks={'critical':critical}
      for seed in [17,29]:
       g=torch.Generator(device='cuda').manual_seed(seed);random=torch.rand(imp.shape,device='cuda',generator=g).argsort(dim=1)[:,:k];masks[f'random{seed}']=torch.zeros_like(critical).scatter_(1,random,True)
      for kind,mask in masks.items():
       edited=taps[l].clone();edited[:,start:]*=1+(alpha-1)*mask[:,:,None];pred=score(edited,l)
       if l==N-1:assert float((pred-clean).abs().max())<2e-4
       out[f'gain_{kind}_l{l+1}_a{alpha}_p{fraction}']=pred.cpu().numpy()
     edited=taps[l].clone();edited[:,start:]*=alpha;out[f'gain_all_l{l+1}_a{alpha}']=score(edited,l).cpu().numpy()
   print('LAYER_DONE',i,e['token'],l+1,round(time.time()-tic,1),flush=True)
  tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(target);dump(OUT/'status.json',dict(scene=i+1,total=len(rows),token=e['token'],seconds=time.time()-tic,split=e['split']));print('SCENE_DONE',i+1,len(rows),e['split'],round(time.time()-tic,1),flush=True)
  if e['split']=='val' and (i+1==len(rows) or rows[i+1]['split']!='val'):report()
 report(final=True)
if __name__=='__main__':main()
