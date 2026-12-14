"""Retrospective exhaustive CV-interaction discovery from frozen measured profiles.
No new test confirmation claim: original primary remains frozen and untouched.
"""
import os,sys,json,time,itertools,hashlib,argparse,csv
from pathlib import Path
import numpy as np
import torch
P=Path('/mnt/data/thanhpv/CV-AD');ROOT=P/'runs/cv_deep_20261209/paper_visual_interactions_20261211';OUT=P/'runs/cv_deep_20261209/patch_interaction_bruteforce_20261212'
sys.path.insert(0,str(P/'experiments/cv_deep'))
from paper_cv_features import all_metrics

def dump(path,data):
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def save(path,**data):
 with path.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**data)
 path.with_suffix('.partial').replace(path)

def pairacc_gpu(scores,y,mask):
 ids=np.flatnonzero(mask);i,j=np.triu_indices(len(ids),1);dy=y[ids[i]]-y[ids[j]];ok=abs(dy)>1e-6;i=ids[i[ok]];j=ids[j[ok]];sign=dy[ok]>0
 if not len(i):return np.full(len(scores),np.nan)
 ti=torch.tensor(i,device='cuda');tj=torch.tensor(j,device='cuda');sign=torch.tensor(sign,device='cuda');result=[]
 for block in np.array_split(scores,max(1,int(np.ceil(len(scores)/64)))):
  s=torch.tensor(block,device='cuda');d=s[:,ti]-s[:,tj];tie=d.abs()<1e-8;good=((d>0)==sign[None])&(~tie);r=(good.sum(1,dtype=torch.float64)+.5*tie.sum(1,dtype=torch.float64))/len(i);result.append(r.cpu().numpy())
 return np.concatenate(result)

def metrics_gpu(scores,y,c,src):
 native=src=='native';valid=np.prod(c[:,:4],axis=1)==1;chosen=scores.argmax(1)
 return dict(quality=pairacc_gpu(scores,y,~native&valid),native=pairacc_gpu(scores,y,native),ooc=pairacc_gpu(scores,y,~native),regret=y.max()-y[chosen],pdms=y[chosen],zero=(np.prod(c[chosen,:4],axis=1)==0).astype(float))

def bootstrap(values,logs):
 values=np.asarray(values,dtype=float);logs=np.array(logs);ok=np.isfinite(values);values=values[ok];logs=logs[ok];unique=sorted(set(logs))
 if not unique:return dict(mean=None,ci95=None,scenes=0,logs=0)
 sums=np.array([values[logs==l].sum() for l in unique]);counts=np.array([(logs==l).sum() for l in unique]);ix=np.random.default_rng(314).integers(len(unique),size=(5000,len(unique)));samples=sums[ix].sum(1)/counts[ix].sum(1)
 return dict(mean=float(values.mean()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),scenes=len(values),logs=len(unique))

def freeze():
 OUT.mkdir(exist_ok=True,parents=True);path=OUT/'DISCOVERY_PROTOCOL.json'
 if path.exists():return
 dump(path,dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='Retrospective exploratory interaction discovery. Prior300scene test results already opened. No new confirmatory test claim or change to original primary.',input=str(ROOT),profiles='355 measured common profiles on300scenes; all3125 on48dense; matchedrandom355. No interpolation or imagined trajectory outcomes.',targets=['quality: correct ordering of fully-valid OOC trajectories with unequal PDMS','native pairaccuracy','regret','invalid choice'],contrasts=['exact pair synergy Qab-Qa-Qb+Q0 with other3original','pair rescue: both singles<=baseline but joint>=baseline+.01','harmful interference: singles>=baseline+.005 but joint<=baseline-.005','minimum edited patches for90percent of available constrained oracle gain','onlyblur / onlysharp / mixedsign / preserveone-suppressrest / uniform visibility','samecamera, spatialdistance, responsecorrelation andedgecontrast','ternary243 template statistics train/validation and retrospective test'],guard='regret<=baseline+1e-8; native>=baseline-.01 if native metric estimable; invalid-choice<=baseline. Quality-ineligible scenes retained as missing.',budget_note='Oracle family maxima have unequal search budgets; not evidence for interaction alone. Exact synergy separates joint from sum of singles. Bootstrap logs not profile rows; all patterns exploratory.',source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))

@torch.inference_mode()
def extract():
 freeze();torch.set_num_threads(3);(OUT/'metrics').mkdir(exist_ok=True);rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];checks=[]
 # Deliberately include score ties, GT near-ties, missing valid pairs.
 rng=np.random.default_rng(19);s=rng.normal(size=(13,12)).astype('float32');s[1]=s[0];s[2]=0;y=np.array([0,0,1,1,.5,.5+1e-7,.3,.6,.7,.8,.9,1.]);c=np.ones((12,8));c[:2,0]=0;src=np.array(['native']*4+['ooc']*8);a=metrics_gpu(s,y,c,src);b=all_metrics(s,y,c,src)
 for key in a:assert np.allclose(a[key],b[key],atol=1e-12,equal_nan=True),key
 checks.append('synthetic_ties_and_partial_GT_parity')
 for ei,e in enumerate(rows):
  token=e['token'];target=OUT/'metrics'/f'{token}.npz'
  if target.exists():continue
  p=np.load(ROOT/'scenes'/token/'profiles.npz');r=np.load(ROOT/'scenes'/token/'random_profiles.npz');g=np.load(ROOT/'oracle'/e['split']/f'{token}.npz');b=np.load(ROOT/'banks'/f'{token}.npz');scores=p['scores'];metrics=metrics_gpu(scores,g['oracle'],g['components'],b['sources']);random=metrics_gpu(r['scores'],g['oracle'],g['components'],b['sources'])
  if ei<3:
   cpu=all_metrics(scores[:13],g['oracle'],g['components'],b['sources'])
   for key in cpu:assert np.allclose(cpu[key],metrics[key][:13],atol=1e-12,equal_nan=True),(token,key)
   checks.append('real_scene_parity_'+token)
  save(target,profiles=p['profiles'],common_count=p['common_count'],**metrics,**{'random_'+k:v for k,v in random.items()});dump(OUT/'status.json',dict(stage='extract',completed=len(list((OUT/'metrics').glob('*.npz'))),total=300,token=token));print('EXTRACT',ei+1,e['split'],token,len(scores),flush=True)
 dump(OUT/'EXTRACT_DONE.json',dict(scenes=300,parity_checks=checks,device=torch.cuda.get_device_name(0)))


def choose(q,mask,profiles):
 take=np.flatnonzero(mask&np.isfinite(q))
 if not len(take):return None
 # Exact maximum first, then sparsest and lowest perturbation among ties.
 k=np.count_nonzero(profiles,axis=1);l1=abs(profiles).sum(1);order=np.lexsort((l1[take],k[take],-q[take]));return int(take[order[0]])

def family_masks(v):
 active=np.count_nonzero(v,axis=1);negative=(v<0).sum(1);positive=(v>0).sum(1)
 return dict(original=active==0,only_blur=(negative>0)&(positive==0),only_sharp=(positive>0)&(negative==0),mixed=(negative>0)&(positive>0),uniform=(v==v[:,0,None]).all(1)&(active>0),preserve_one_blur_rest=(negative==4)&(positive==0)&(active==4),**{f'at_most_{k}':active<=k for k in range(1,6)})

def analyze():
 freeze();assert (OUT/'EXTRACT_DONE.json').exists();manifest=json.loads((ROOT/'data/manifest.json').read_text());rows=manifest['scenes'];scene=[];family=[];pairs=[];templates=[];minimal=[];bestprofiles=[];curve=[];examples=[]
 for ei,e in enumerate(rows):
  token=e['token'];z=np.load(OUT/'metrics'/f'{token}.npz');v=z['profiles'];q=z['quality'];q0=float(q[0]);base=dict(token=token,log=e['log'],split=e['split'],location=e['map_location']);p=np.load(ROOT/'scenes'/token/'profiles.npz');regions=json.loads(str(p['top_regions']));bank=np.load(ROOT/'banks'/f'{token}.npz');descriptor=p['descriptor'];offset=len(bank['ego'][-1])+12;roi=descriptor[offset:offset+50].reshape(5,10);potential=np.load(ROOT/'scenes'/token/'spatial56.npz')['potential'][p['top_spatial_indices']];lookup={tuple(a):i for i,a in enumerate(v)};guard=(z['regret']<=z['regret'][0]+1e-8)&(z['zero']<=z['zero'][0]);guard &= z['native']>=z['native'][0]-.01 if np.isfinite(z['native'][0]) else True;guard[0]=True;eligible=np.isfinite(q0);active=np.count_nonzero(v,axis=1)
  common=int(z['common_count']);ternary=np.isin(v,[-1.,0.,1.]).all(1);assert ternary.sum()==243
  if eligible:
   best=choose(q,guard,v);unconstrained=choose(q,np.ones(len(v),bool),v);gain=float(q[best]-q0);near=guard&(q>=q[best]-.005);minimum=int(active[guard&(q>=q0+.9*gain-1e-10)].min()) if gain>1e-6 else 0
   bestprofiles.append(dict(**base,profile=v[best].tolist(),quality_gain=gain,unconstrained_gain=float(q[unconstrained]-q0),edits=int(active[best]),minimum_edits_for90percent_gain=minimum,near_best_profiles=int(near.sum()),near_best_mixed_fraction=float(np.mean(((v[near]<0).any(1))&((v[near]>0).any(1)))),f1_minus_others=float(v[best,0]-v[best,1:].mean()),regret_delta=float(z['regret'][best]-z['regret'][0]),native_delta=float(z['native'][best]-z['native'][0]),profile_index=best))
   for name,mask in family_masks(v).items():
    idx=choose(q,(mask| (active==0))&guard,v);count=int(mask.sum());family.append(dict(**base,family=name,budget=count,quality_gain=float(q[idx]-q0),index=idx,unselected_mean_delta=float(np.mean(q[mask]-q0)) if count else None))
   for k in range(1,6):
    idx=choose(q,guard&(active<=k),v);curve.append(dict(**base,edits=k,quality_gain=float(q[idx]-q0),index=idx))
   for ix in np.flatnonzero(ternary):templates.append(dict(**base,index=int(ix),profile=v[ix].tolist(),gain=float(q[ix]-q0),safe=bool(guard[ix]),regret_delta=float(z['regret'][ix]-z['regret'][0]),native_delta=float(z['native'][ix]-z['native'][0])))
  # Scores of isolated full-strength blur for measured candidate-response correlation.
  ids=p['diverse_ids'];ss=p['scores'];isolated=[]
  for a in range(5):
   x=np.zeros(5);x[a]=-1;d=ss[lookup[tuple(x)],ids]-ss[0,ids];isolated.append(d-d.mean())
  amounts=[-1.,-.5,.5,1.] if e['dense5'] else [-1.,1.]
  for a,b in itertools.combinations(range(5),2):
   ra,rb=regions[a],regions[b];den=float(np.linalg.norm(isolated[a])*np.linalg.norm(isolated[b]));corr=float(isolated[a]@isolated[b]/den) if den>1e-12 else None
   for x,y in itertools.product(amounts,repeat=2):
    ab=np.zeros(5);ab[a]=x;ab[b]=y;sa=np.zeros(5);sa[a]=x;sb=np.zeros(5);sb[b]=y;ij=lookup[tuple(ab)];ia=lookup[tuple(sa)];ib=lookup[tuple(sb)];gain=float(q[ij]-q0);ga=float(q[ia]-q0);gb=float(q[ib]-q0);synergy=gain-ga-gb;rescue=bool(eligible and guard[ij] and ga<=1e-6 and gb<=1e-6 and gain>=.01);interference=bool(eligible and ga>=.005 and gb>=.005 and gain<=-.005)
    item=dict(**base,feature_a=a+1,feature_b=b+1,level_a=x,level_b=y,sign_family='mixed' if x*y<0 else ('blur_blur' if x<0 else 'sharp_sharp'),gain=gain,single_a_gain=ga,single_b_gain=gb,synergy=synergy,safe=bool(guard[ij]),rescue=rescue,harmful_interference=interference,same_camera=ra['camera']==rb['camera'],distance_px=float(np.hypot(ra['x']-rb['x'],ra['y']-rb['y'])) if ra['camera']==rb['camera'] else None,response_correlation=corr,edge_a=float(roi[a,6]),edge_b=float(roi[b,6]),potential_a=float(potential[a]),potential_b=float(potential[b]),regret_delta=float(z['regret'][ij]-z['regret'][0]),native_delta=float(z['native'][ij]-z['native'][0]),profile_index=ij)
    pairs.append(item)
    if rescue and e['split']=='train':examples.append(item)
  pairscene=[x for x in pairs[-10*len(amounts)**2:] if np.isfinite(x['gain'])];scene.append(dict(**base,eligible=bool(eligible),full5=bool(e['dense5']),baseline_quality=q0,rescue=any(x['rescue'] for x in pairscene),harmful_interference=any(x['harmful_interference'] for x in pairscene),largest_safe_pair_gain=max([0.]+[x['gain'] for x in pairscene if x['safe']]),largest_pair_synergy=max([0.]+[x['synergy'] for x in pairscene])))
  print('ANALYZE',ei+1,token,flush=True)
 # Aggregate at scene then cluster bootstrap logs; never count profiles as samples.
 groups={}
 for split in ['train','val','test']:
  sr=[x for x in scene if x['split']==split];eligible=[x for x in sr if x['eligible']];fr=[x for x in family if x['split']==split];bp=[x for x in bestprofiles if x['split']==split];groups[split]=dict(scenes=len(sr),eligible=len(eligible),logs=len({x['log'] for x in sr}),rescue_scenes=sum(x['rescue'] for x in eligible),harmful_interference_scenes=sum(x['harmful_interference'] for x in eligible),constrained_oracle_gain=bootstrap([x['quality_gain'] for x in bp],[x['log'] for x in bp]),minimum_edits90_hist=dict(collections_counter(x['minimum_edits_for90percent_gain'] for x in bp)),best_family_counts=dict(collections_counter('mixed' if min(x['profile'])<0 and max(x['profile'])>0 else 'only_blur' if min(x['profile'])<0 else 'only_sharp' if max(x['profile'])>0 else 'identity' for x in bp)),family_ceiling={name:bootstrap([x['quality_gain'] for x in fr if x['family']==name],[x['log'] for x in fr if x['family']==name]) for name in family_masks(np.zeros((1,5)))})
 # Fixed profile patterns: train-only selection, val evaluation; old test descriptive.
 ids=sorted({x['index'] for x in templates});template_summary=[]
 for ix in ids:
  rr=[x for x in templates if x['index']==ix];item=dict(index=ix,profile=rr[0]['profile'])
  for split in ['train','val','test']:
   rs=[x for x in rr if x['split']==split];item[split]=dict(mean_gain=float(np.mean([x['gain'] for x in rs])),safe_fraction=float(np.mean([x['safe'] for x in rs])),mean_regret_delta=float(np.mean([x['regret_delta'] for x in rs])),native_delta=float(np.nanmean([x['native_delta'] for x in rs])))
  template_summary.append(item)
 fixed=sorted(template_summary,key=lambda x:x['train']['mean_gain'],reverse=True)[:10]
 # Relation hypotheses: distribution of exact synergy per scene and stratum.
 relation=[]
 for split in ['train','val','test']:
  for name,condition in [('mixed',lambda x:x['sign_family']=='mixed'),('blur_blur',lambda x:x['sign_family']=='blur_blur'),('sharp_sharp',lambda x:x['sign_family']=='sharp_sharp'),('same_camera',lambda x:x['same_camera']),('different_camera',lambda x:not x['same_camera']),('response_aligned',lambda x:x['response_correlation'] is not None and x['response_correlation']>=.7),('response_opposed',lambda x:x['response_correlation'] is not None and x['response_correlation']<=-.7)]:
   rr=[x for x in pairs if x['split']==split and condition(x) and np.isfinite(x['synergy'])];units=[]
   for t in sorted({x['token'] for x in rr}):
    ss=[x for x in rr if x['token']==t];units.append(dict(log=ss[0]['log'],mean_synergy=float(np.mean([x['synergy'] for x in ss])),positive_fraction=float(np.mean([x['synergy']>=.01 for x in ss])),safe_rescue_fraction=float(np.mean([x['rescue'] for x in ss]))))
   relation.append(dict(split=split,stratum=name,scene_mean_synergy=bootstrap([x['mean_synergy'] for x in units],[x['log'] for x in units]),positive_synergy_fraction=bootstrap([x['positive_fraction'] for x in units],[x['log'] for x in units]),safe_rescue_fraction=bootstrap([x['safe_rescue_fraction'] for x in units],[x['log'] for x in units])))
 # Log-balanced examples selected on training only.
 picked=[];seen=set()
 for ex in sorted(examples,key=lambda x:x['gain'],reverse=True):
  if ex['log'] in seen:continue
  picked.append(ex);seen.add(ex['log'])
  if len(picked)==6:break
 result=dict(scope='POST-HOC exploratory measured brute-force. Prior test already opened; only future new logs can confirm a newly designed A.',groups=groups,fixed_templates_ranked_on_train_only=fixed,relation_patterns=relation,training_rescue_examples=picked,profile_rows=sum(len(np.load(OUT/'metrics'/f"{e['token']}.npz")['profiles']) for e in rows),pair_rows=len(pairs),original_primary=json.loads((ROOT/'PRIMARY_RESULTS.json').read_text())['primary'],guard=json.loads((OUT/'DISCOVERY_PROTOCOL.json').read_text())['guard'])
 dump(OUT/'PATTERNS.json',result);dump(OUT/'PER_SCENE.json',dict(scenes=scene,best_profiles=bestprofiles,families=family,sparsity_curves=curve))
 for name,data in [('exact_pair_interactions',pairs),('fixed_templates',template_summary),('oracle_best_profiles',bestprofiles),('family_ceiling',family),('sparsity_curves',curve)]:
  if data:
   with (OUT/(name+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 dump(OUT/'DONE.json',dict(scenes=300,profile_rows=result['profile_rows'],pair_rows=len(pairs),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));print('BRUTE_FORCE_DONE',flush=True)

def collections_counter(values):
 from collections import Counter
 return {str(k):v for k,v in Counter(values).items()}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['extract','analyze','all']);args=p.parse_args()
 if args.stage in ['extract','all']:extract()
 if args.stage in ['analyze','all']:analyze()
