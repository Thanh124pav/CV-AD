"""Exact labels for arbitrary3/4/5patch interventions and score-null controls."""
from patch_interaction_bruteforce import *
OLD_DISC=OUT;OUT=P/'runs/cv_deep_20261209/multipatch_learning_20261213'


def anchored_components(values,profiles):
 levels=np.unique(profiles);l=len(levels);zero=int(np.flatnonzero(levels==0)[0]);coords=np.searchsorted(levels,profiles);flat=np.ravel_multi_index(coords.T,(l,)*5);assert len(np.unique(flat))==l**5
 ordered=np.empty(len(values),dtype='float64');ordered[flat]=values;grid=ordered.reshape((l,)*5);mobius=grid.copy();maximum=grid.copy()
 for axis in range(5):
  null=np.take(mobius,[zero],axis=axis).copy();mobius=mobius-null;sl=[slice(None)]*5;sl[axis]=slice(zero,zero+1);mobius[tuple(sl)]=null
  maximum=np.maximum(maximum,np.take(maximum,[zero],axis=axis))
 proper=np.full(len(values),-np.inf)
 for axis in range(5):
  child=coords.copy();child[:,axis]=zero;ci=np.ravel_multi_index(child.T,(l,)*5);v=maximum.reshape(-1)[ci];proper=np.maximum(proper,np.where(profiles[:,axis]!=0,v,-np.inf))
 proper[np.count_nonzero(profiles,axis=1)==0]=values[0]
 return mobius.reshape(-1)[flat],proper


def selfcheck():
 profiles=np.array(list(itertools.product([-1.,0.,1.],repeat=5)));f=2+profiles[:,0]+3*profiles[:,0]*profiles[:,1]*profiles[:,2];m,p=anchored_components(f,profiles);active=profiles!=0;expected=np.zeros(len(f));expected[(active.sum(1)==0)]=2;expected[(active.sum(1)==1)&active[:,0]]=profiles[(active.sum(1)==1)&active[:,0],0];mask=(active.sum(1)==3)&active[:,:3].all(1);expected[mask]=3*np.prod(profiles[mask,:3],axis=1);assert np.allclose(m,expected)
 # Compare maxima of all proper subsets against explicit enumeration.
 for i in [0,13,40,100,242]:
  on=np.flatnonzero(profiles[i]);values=[]
  for bits in itertools.product([0,1],repeat=len(on)):
   if all(bits):continue
   candidate=np.zeros(5);candidate[on]=profiles[i,on]*bits;ix=np.flatnonzero((profiles==candidate).all(1))[0];values.append(f[ix])
  if values:assert p[i]==max(values),(i,p[i],max(values))
 return dict(passed=True,checks=['pure third-order Mobius recovery','constant and first-order separation','proper-subset maximum vs exhaustive subsets'])

@torch.inference_mode()
def main():
 OUT.mkdir(exist_ok=True,parents=True);(OUT/'labels').mkdir(exist_ok=True);dump(OUT/'LABEL_SELFCHECK.json',selfcheck());rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes']
 if not (OUT/'PROTOCOL.json').exists():dump(OUT/'PROTOCOL.json',dict(scope='Exploratory supervised multi-patch interaction labels; original test opened only after frozen prediction gate; mechanism analyses exploratory. CNN/MLP results will need new independent logs for confirmation.',targets=['quality gain vs original','quality delta vs score-additive null','quality delta vs pair-only score null','native pairaccuracy delta','regret delta','invalid choice delta'],threshold=.005,order='Number of actively changed patches; not semantic objects.3^5onall300;5^5on48closed grids.112extraOArows excluded where subsets unmeasured.',labels=['helpful/harmful/neutral qualitygain','helpful/harmful score-nonadditivity','higher-order beyond-pairs effect','all-active-patches-essential vs bestproper-subset','strict oracle safetyguard'],density='Report scenes/logs separately; never treat all configurations as independent scenes.',cnn_plan=dict(models=['dose_mlp','additive_cnn','joint_cnn_mlp'],seeds=[11,23,47],epochs=40,train='original30trainlogs',validation='original20validationlogs checkpoint selection',test='original50testlogs retrospective only',inputs='five RGBpatches+localcontext,geometry/ego,visibility levels. No labels/oracle/future as input.',targets='six regression heads, missing-target masking, equal-scene training',selection='predictedquality>0,predictednative>=-.01,predictedregret<=0,predictedzero<=.005,identity fallback'),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 records=[]
 for ei,e in enumerate(rows):
  token=e['token'];target=OUT/'labels'/f'{token}.npz';p=np.load(ROOT/'scenes'/token/'profiles.npz');v0=p['profiles'];take=np.arange(len(v0)) if e['dense5'] else np.flatnonzero(np.isin(v0,[-1.,0.,1.]).all(1));v=v0[take];z=np.load(OLD_DISC/'metrics'/f'{token}.npz');active=np.count_nonzero(v,axis=1)
  if not target.exists():
   scores=p['scores'];s0=scores[0];lookup={tuple(x):i for i,x in enumerate(v0)};single=[]
   for f in range(5):
    ix=[]
    for vis in v:
     x=np.zeros(5);x[f]=vis[f];ix.append(lookup[tuple(x)])
    single.append(np.array(ix))
   additive=np.broadcast_to(s0,(len(v),len(s0))).copy()
   for f in range(5):additive+=scores[single[f]]-s0
   paironly=additive.copy()
   for a,b in itertools.combinations(range(5),2):
    ix=[]
    for vis in v:
     x=np.zeros(5);x[[a,b]]=vis[[a,b]];ix.append(lookup[tuple(x)])
    residual=scores[np.array(ix)]-scores[single[a]]-scores[single[b]]+s0;residual[(v[:,a]==0)|(v[:,b]==0)]=0;paironly+=residual
   paironly[active<=2]=scores[take][active<=2];g=np.load(ROOT/'oracle'/e['split']/f'{token}.npz');bank=np.load(ROOT/'banks'/f'{token}.npz');pairmetrics=metrics_gpu(paironly,g['oracle'],g['components'],bank['sources']);oldnull=np.load(OLD_DISC/'additive_null/scenes'/f'{token}.npz');assert np.array_equal(oldnull['indices'],take);q=z['quality'][take];q0=q[0];interaction=q-oldnull['quality'];interaction[active<=1]=0.;higher=q-pairmetrics['quality'];higher[active<=2]=0.;native=z['native'][take]-z['native'][0];regret=z['regret'][take]-z['regret'][0];zero=z['zero'][take]-z['zero'][0];targets=np.c_[q-q0,interaction,higher,native,regret,zero].astype('float32');mobius,proper=anchored_components(q,v);necessity=q-proper;guard=(regret<=1e-8)&(zero<=0);guard&=native>=-.01 if np.isfinite(z['native'][0]) else True;labels=np.where(targets[:,:3]>=.005,1,np.where(targets[:,:3]<=-.005,-1,0)).astype('int8');labels[~np.isfinite(targets[:,:3])]=-9;essential=(necessity>=.005)&guard;useful=(targets[:,0]>=.005)&guard
   ids=p['diverse_ids'];res=scores[take][:,ids]-paironly[:,ids];res-=res.mean(1,keepdims=True);scale=max(float(s0[ids].std()),1e-3)
   save(target,profiles=v,source_indices=take,active_count=active,targets=targets,target_names=np.array(['quality','interaction','higher_order','native','regret','zero']),signed_labels=labels,mobius_quality=mobius,necessity_margin=necessity,essential=essential,oracle_guard=guard,useful=useful,score_residual_beyond_pairs=np.sqrt(np.mean(res**2,axis=1))/scale)
  lab=np.load(target)
  for k in range(1,6):
   mask=active==k;qfinite=np.isfinite(lab['targets'][:,0]);eligible=mask&qfinite;records.append(dict(token=token,log=e['log'],split=e['split'],order=k,profiles=int(mask.sum()),eligible_profiles=int(eligible.sum()),helpful=int(np.sum(eligible&(lab['signed_labels'][:,0]==1))),safe_helpful=int(np.sum(eligible&lab['useful'])),nonadditive_helpful=int(np.sum(eligible&(lab['signed_labels'][:,1]==1))),higher_order_helpful=int(np.sum(eligible&(lab['signed_labels'][:,2]==1))),safe_higher_order_helpful=int(np.sum(eligible&lab['useful']&(lab['signed_labels'][:,2]==1))),essential=int(np.sum(eligible&lab['essential'])),mean_abs_mobius=float(np.nanmean(abs(lab['mobius_quality'][mask]))) if np.any(eligible) else None))
  print('MULTI_LABEL',ei+1,e['split'],token,len(v),flush=True)
 coverage=[]
 for split in ['train','val','test']:
  for k in range(1,6):
   rs=[x for x in records if x['split']==split and x['order']==k];coverage.append(dict(split=split,order=k,scenes=len(rs),logs=len({x['log'] for x in rs}),**{name:sum(x[name] for x in rs) for name in ['profiles','eligible_profiles','helpful','safe_helpful','nonadditive_helpful','higher_order_helpful','safe_higher_order_helpful','essential']},scenes_with_safe_higher_order=sum(x['safe_higher_order_helpful']>0 for x in rs),scenes_with_essential=sum(x['essential']>0 for x in rs)))
 dump(OUT/'LABEL_SUMMARY.json',dict(coverage=coverage,per_scene=records,scope='Order is active patch count. Raw row counts not independent evidence. Higher-order helpful means actual accuracy exceeds pair-score null by>=.5pp. Essential means fullconfiguration beats every proper subset at same levels by>=.5pp, with oracle guards.'))
 dump(OUT/'LABELS_DONE.json',dict(scenes=len(rows),profiles=sum(x['profiles'] for x in records)+len(rows),orders={str(k):sum(x['profiles'] for x in records if x['order']==k) for k in range(1,6)}));print('MULTIPATCH_LABELS_DONE',flush=True)

if __name__=='__main__':main()
