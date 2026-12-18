"""Generate frozen predictions; validation selection; single held-out evaluation.
No test outcomes are used by selection or integration gates.
"""
import argparse,json,re,time,concurrent.futures
from pathlib import Path
import numpy as np,torch
from ranking import rank_metrics
P=Path('/mnt/data/thanhpv/CV-AD');OLD=P/'runs/toad_visual_grounding_20261209_0143';R=P/'runs/toad_visual_grounding_20261209_0143_v2'

def compose(logits,v2):
 p=1/(1+np.exp(-np.clip(logits[:,:8 if v2 else 6],-40,40)))
 if v2:return p[:,:4].prod(-1)*(5*p[:,4]+5*p[:,5]+2*p[:,6]+2*p[:,7])/14
 return p[:,0]*p[:,1]*(5*p[:,2]+5*p[:,3]+2*p[:,4])/12

@torch.inference_mode()
def predictions(v2):
 if v2:
  from train_heads_shared_bank import Head,features
  from train_gtrs_heads_shared_bank import TokenHead
 else:
  from train_heads import Head,features
  from train_gtrs_heads import TokenHead
 rows=json.loads((P/'data/manifest.json').read_text())['scenes'];out=R/'predictions';out.mkdir(exist_ok=True)
 for config in sorted((R/'configs').glob('*.json')):
  name=config.stem
  if not name.startswith(('d3_','d6_','d9_','d12_','gtrs_d','drivor_decoder_d')):continue
  checkpoint=R/'checkpoints'/f'{name}.pt'
  if not checkpoint.exists():continue
  target=out/f'{name}.npz'
  if target.exists():continue
  state=torch.load(checkpoint,map_location='cpu',weights_only=True);cfg=state['config'];gtrs=name.startswith('gtrs_');decoder=name.startswith('drivor_decoder_')
  model=(TokenHead() if (gtrs or decoder) else Head()).cuda().eval();model.load_state_dict(state['state_dict'],strict=True)
  saved={}
  for e in rows:
   token=e['token']
   with np.load(R/'candidate_bank'/f'{token}.npz') as b:
    ego=torch.from_numpy(b['ego'][-1]).float().cuda()
    if gtrs or decoder:
     feature_name=f'{token}_gtrs_visual_depth.npz' if gtrs else f'{token}_drivor_depth.npz'
     with np.load(R/'cross_bank'/feature_name) as f,np.load(R/'cross_bank'/f'{token}_gtrs.npz') as c:
      x=torch.from_numpy(f[f"features_{cfg['depth']}"]).float().cuda();tr=torch.from_numpy(c['trajectories40'][:,4::5]).float().cuda();logits=model(x,tr,ego)
    else:
     g,l=features(b,cfg['depth'],cfg['region']);tr=torch.from_numpy(b['trajectories']).float().cuda();logits=model(g,l,tr,ego)
    saved[token]=logits.cpu().numpy()
  np.savez_compressed(target,**saved);print('PREDICTED',name,len(saved),flush=True)
 # Donor visual negative control is fitted once: same head, same trajectories and ego.
 if (R/'configs/scene_shuffle_donors.json').exists():
  from build_bank import corridor_weights,pooled_features
  donors=json.loads((R/'configs/scene_shuffle_donors.json').read_text())
  for region in ['global','local']:
   for seed in [2,3,5]:
    name=f'd12_{region}_expanded_s{seed}';target=out/f'{name}__shuffle.npz'
    if target.exists():continue
    checkpoint=R/'checkpoints'/f'{name}.pt'
    if not checkpoint.exists():continue
    state=torch.load(checkpoint,map_location='cpu',weights_only=True);model=Head().cuda().eval();model.load_state_dict(state['state_dict']);saved={}
    for e in rows:
     token=e['token']
     with np.load(R/'candidate_bank'/f'{token}.npz') as b,np.load(R/'candidate_bank'/f"{donors[token]}.npz") as donor:
      tr=torch.from_numpy(b['trajectories']).float().cuda();ego=torch.from_numpy(b['ego'][-1]).float().cuda();n=len(tr)
      if region=='global':g=torch.from_numpy(donor['global_12']).float().cuda()[None].expand(n,-1);l=g
      else:
       weights=corridor_weights(tr,b['ks'],b['rts']);g,l,_=pooled_features(torch.from_numpy(donor['patches_12']).cuda(),weights);g=g[None].expand(n,-1)
      saved[token]=model(g,l,tr,ego).cpu().numpy()
    np.savez_compressed(target,**saved);print('PREDICTED SHUFFLE',name,flush=True)

def metric_job(job):
 e,model,method,score,oracle,source,distance=job
 return dict(token=e['token'],log=e['log'],split=e['split'],model=model,method=method,**rank_metrics(score,oracle,source,distance))

def evaluate(v2):
 rows=json.loads((P/'data/manifest.json').read_text())['scenes'];predfiles={p.stem:np.load(p) for p in (R/'predictions').glob('*.npz')}
 selected=json.loads((R/'configs/selected_depths.json').read_text());decoderselected=json.loads((R/'configs/selected_drivor_decoder_depths.json').read_text()) if (R/'configs/selected_drivor_decoder_depths.json').exists() else {};gselected=json.loads((R/'configs/selected_gtrs_depths.json').read_text());jobs=[]
 for e in rows:
  if e['split']=='train':continue
  token=e['token'];b=np.load(R/'candidate_bank'/f'{token}.npz');oracle=np.load(R/'metrics'/f'{token}_oracle.npz')['oracle'];sources=b['sources'];distance=b['native_distance']
  def add(method,score,model='drivor',y=oracle,src=sources,dist=distance):jobs.append((e,model,method,np.asarray(score),y,src,dist))
  add('original',b['baseline'])
  visual=R/'metrics'/f'{token}_visual.npz'
  with np.load(visual) as z:
   for k in z.files:
    if k.endswith(('_blur','_sharpen')):add(k,z[k])
  for suffix,keys in [('scene_shuffle',['shuffled']),('context',['native_reference','independent_reference','single_query'])]:
   path=R/'metrics'/f'{token}_{suffix}.npz'
   if path.exists():
    with np.load(path) as z:
     for k in keys:add('original_scene_shuffle' if k=='shuffled' else k,z[k])
  g=np.load(R/'cross_bank'/f'{token}_gtrs.npz');go=np.load(R/'cross_bank'/f'{token}_oracle.npz')['oracle'];gs=np.where(g['sources']=='gtrs_native_top64','native','new');gd=g['gtrs_distance']
  add('original',g['gtrs_score'],'gtrs',go,gs,gd)
  with np.load(R/'cross_bank'/f'{token}_gtrs_visual_depth.npz') as z:
   for k in z.files:
    if k.endswith(('_blur','_sharpen')):add(k,z[k],'gtrs',go,gs,gd)
  shared=np.isfinite(go)&~np.isin(g['sources'],['native','gtrs_native_top64']);sharedsrc=np.array(['new']*int(shared.sum()))
  add('original',g['gtrs_score'][shared],'gtrs_shared_ooc',go[shared],sharedsrc,gd[shared])
  # Original cross-model comparison uses exactly the same candidate pairs and target.
  with np.load(R/'cross_bank'/f'{token}_drivor.npz') as z:
   add('original_common',z['drivor_score'],'drivor_common',go,np.where(g['sources']=='native','native','new'),z['drivor_distance'])
   add('original',z['drivor_score'][shared],'drivor_shared_ooc',go[shared],sharedsrc,z['drivor_distance'][shared])
  for name,f in predfiles.items():
   isg=name.startswith('gtrs_');logits=f[token];kw=('gtrs',go,gs,gd) if isg else ('drivor',oracle,sources,distance)
   add(name,logits[:,-1],*kw);add(name+'__components',compose(logits,v2),*kw)
   if v2 and (isg or name.startswith('drivor_decoder_')):add(name,logits[shared,-1],'gtrs_shared_ooc' if isg else 'drivor_shared_ooc',go[shared],sharedsrc,gd[shared] if isg else distance[shared])
  for setting in ['expanded','native']:
   for seed in [2,3,5]:
    key=f'{setting}_s{seed}';name=selected[key];gn=gselected[key]
    add(f'selected_{setting}_s{seed}',predfiles[name][token][:,-1]);add(f'selected_{setting}_s{seed}__components',compose(predfiles[name][token],v2))
    add(f'gtrs_selected_{setting}_s{seed}',predfiles[gn][token][:,-1],'gtrs',go,gs,gd)
    if key in decoderselected:
     add(f'drivor_decoder_selected_{setting}_s{seed}',predfiles[decoderselected[key]][token][:,-1])
     if v2:add(f'drivor_decoder_selected_{setting}_s{seed}',predfiles[decoderselected[key]][token][shared,-1],'drivor_shared_ooc',go[shared],sharedsrc,distance[shared])
    if v2:add(f'gtrs_selected_{setting}_s{seed}',predfiles[gn][token][shared,-1],'gtrs_shared_ooc',go[shared],sharedsrc,gd[shared])
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
  metrics=list(pool.map(metric_job,jobs,chunksize=16))
 (R/'metrics/per_scene.json').write_text(json.dumps(metrics,indent=2));print('METRICS WRITTEN',len(metrics),'rows',flush=True)
 summarize(metrics)

METRICS=['native_acc','new_acc','mixed_acc','all_tau','new_tau','new_spearman','regret','native_regret','new_regret','selected_oracle']
def group_method(s):return re.sub(r'_s[235](?=__|$)','',s)
def collapsed(rows,model,method,split):
 selected=[r for r in rows if r['model']==model and group_method(r['method'])==method and r['split']==split];by={}
 for r in selected:by.setdefault(r['token'],[]).append(r)
 return {t:{'log':rs[0]['log'],**{k:float(np.nanmean([r[k] for r in rs])) for k in METRICS}} for t,rs in by.items()}
def bootstrap(values,logs=None):
 values=np.asarray(values,dtype=float);keep=np.isfinite(values);values=values[keep]
 if len(values)==0:return dict(mean=None,lo=None,hi=None,n=0)
 rng=np.random.default_rng(2)
 if logs is None:samples=values[rng.integers(len(values),size=(2000,len(values)))].mean(-1)
 else:
  logs=np.asarray(logs)[keep];unique=np.unique(logs)
  sums=np.array([values[logs==log].sum() for log in unique]);counts=np.array([(logs==log).sum() for log in unique]);draw=rng.integers(len(unique),size=(2000,len(unique)));samples=sums[draw].sum(-1)/counts[draw].sum(-1)
 return dict(mean=float(values.mean()),lo=float(np.percentile(samples,2.5)),hi=float(np.percentile(samples,97.5)),n=len(values))
def summarize(rows):
 groups=sorted({(r['model'],group_method(r['method'])) for r in rows});summaries={}
 for model,method in groups:
  for split in ['val','test']:
   data=collapsed(rows,model,method,split);key=f'{model}/{method}/{split}'
   summaries[key]={k:bootstrap([v[k] for v in data.values()]) for k in METRICS};summaries[key]['logs']=len({v['log'] for v in data.values()})
 comparisons=[('drivor','drivor_decoder_d4_expanded','original'),('drivor','d12_global_expanded__components','original'),('drivor','d12_local_expanded__components','original'),('gtrs','gtrs_d3_expanded','original'),('gtrs','gtrs_d3_expanded__components','original'),('drivor','drivor_decoder_selected_expanded','drivor_decoder_d4_expanded'),('drivor','critical_sharpen','original'),('drivor','critical_sharpen','shifted_sharpen'),('drivor','critical_blur','shifted_blur'),('gtrs','critical_sharpen','original'),('gtrs','critical_sharpen','shifted_sharpen'),('gtrs','critical_blur','shifted_blur'),('drivor','d12_local_expanded','d12_random_expanded'),('drivor','d12_local_expanded','d12_global_expanded'),('drivor','selected_expanded','d12_local_expanded'),('drivor','selected_native','d12_local_native'),('gtrs','gtrs_selected_expanded','gtrs_d3_expanded'),('gtrs','gtrs_selected_native','gtrs_d3_native'),('drivor','d12_global_expanded','d12_zero_expanded'),('drivor','d12_local_expanded','d12_zero_expanded'),('drivor','d12_multiscale_expanded','d12_local_expanded'),('drivor','original_scene_shuffle','original'),('drivor','native_reference','original'),('drivor','independent_reference','original'),('drivor','single_query','original')]
 for model,method in groups:
  if method.endswith('__components'):comparisons.append((model,method,method.removesuffix('__components')))
  if method.endswith('__shuffle'):comparisons.append((model,method,method.removesuffix('__shuffle')))
 deltas={}
 for model,a,b in comparisons:
  for split in ['val','test']:
   aa=collapsed(rows,model,a,split);bb=collapsed(rows,model,b,split);tokens=sorted(set(aa)&set(bb))
   if not tokens:continue
   values={k:[aa[t][k]-bb[t][k] for t in tokens] for k in METRICS};logs=[aa[t]['log'] for t in tokens]
   deltas[f'{model}/{a}-{b}/{split}']={k:{'scene':bootstrap(v),'log':bootstrap(v,logs)} for k,v in values.items()}
 # Paired original fixed/dynamic contrast on the exact same independent/CEM-only pairs.
 for split in ['val','test']:
  aa=collapsed(rows,'drivor_shared_ooc','original',split);bb=collapsed(rows,'gtrs_shared_ooc','original',split);tokens=sorted(set(aa)&set(bb));logs=[aa[t]['log'] for t in tokens]
  deltas[f'cross/drivor-gtrs_shared_ooc/{split}']={k:{'scene':bootstrap([aa[t][k]-bb[t][k] for t in tokens]),'log':bootstrap([aa[t][k]-bb[t][k] for t in tokens],logs)} for k in METRICS}
 (R/'metrics/summary.json').write_text(json.dumps(summaries,indent=2));(R/'metrics/paired_deltas.json').write_text(json.dumps(deltas,indent=2))
 # Only validation is consulted for deciding whether an online run is justified.
 gates={}
 for model,method,baseline in [('drivor','drivor_decoder_d4_expanded','original'),('drivor','d12_global_expanded__components','original'),('drivor','d12_local_expanded__components','original'),('gtrs','gtrs_d3_expanded','original'),('gtrs','gtrs_d3_expanded__components','original'),('drivor','drivor_decoder_selected_expanded','drivor_decoder_d4_expanded'),('drivor','native_reference','original'),('drivor','single_query','original'),('drivor','selected_expanded','d12_local_expanded'),('gtrs','gtrs_selected_expanded','gtrs_d3_expanded'),('drivor','d12_local_expanded','d12_global_expanded')]:
  key=f'{model}/{method}-{baseline}/val'
  if key not in deltas:continue
  d=deltas[key];vals=[d[k]['scene']['mean'] for k in ['new_acc','native_acc','regret']];gate=all(v is not None for v in vals) and vals[0]>=.02 and vals[1]>=-.01 and vals[2]<0
  gates[f'{model}/{method}']=dict(pass_validation=bool(gate),baseline=baseline,validation_delta={k:d[k]['scene']['mean'] for k in ['new_acc','native_acc','regret']})
 (R/'configs/integration_gates.json').write_text(json.dumps(gates,indent=2));print('SUMMARY COMPLETE; validation gates saved; held-out not used by gate code',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--v1',action='store_true');p.add_argument('--metrics-only',action='store_true');p.add_argument('--predict-only',action='store_true');args=p.parse_args()
 if args.v1:R=OLD
 if not args.metrics_only:predictions(not args.v1)
 if not args.predict_only:evaluate(not args.v1)
