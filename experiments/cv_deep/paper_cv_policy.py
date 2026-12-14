"""Train/validate scene-conditional blur selector; freeze before official test labels."""
from paper_cv_features import *
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
import joblib,hashlib,itertools
TARGETS=['quality','regret','native']
SEEDS=[11,23,47]


def choose(pred,tau,regret_limit):
 q,r,n=pred;allowed=(q>tau)&(r<=regret_limit)&(n>=-.01);utility=q-np.maximum(r,0);utility=np.where(allowed,utility,-np.inf);chosen=int(np.argmax(utility));return chosen if allowed.any() else 0

def train(rows):
 (OUT/'models').mkdir(exist_ok=True);trainrows=[e for e in rows if e['split']=='train'];valrows=[e for e in rows if e['split']=='val'];cache={};xs=[];ys={k:[] for k in TARGETS}
 for e in trainrows+valrows:
  z,x,m=teacher(e);cache[e['token']]=(x,m)
  if e['split']=='train':
   xs.append(x)
   for k in TARGETS:ys[k].append(m[k]-m[k][0])
 xtrain=np.concatenate(xs);offset=0;rows_by_log={}
 for e,x in zip(trainrows,xs):rows_by_log.setdefault(e['log'],[]).extend(range(offset,offset+len(x)));offset+=len(x)
 targets={k:np.concatenate(v) for k,v in ys.items()};valbaseline={k:float(np.nanmean([cache[e['token']][1][k][0] for e in valrows])) for k in TARGETS};candidates=[];trained={}
 for leaves,l2 in itertools.product([7,15],[1.,10.]):
  key=f'hgb_l{leaves}_r{l2}';models=[]
  for seed in SEEDS:
   rng=np.random.default_rng(seed);loglist=sorted(rows_by_log);sampled=rng.choice(loglist,size=len(loglist),replace=True);resample=np.concatenate([rows_by_log[log] for log in sampled]);one=[]
   for target in TARGETS:
    keep=resample[np.isfinite(targets[target][resample])]
    if not len(keep):
     m=DummyRegressor(strategy='constant',constant=0.).fit(xtrain[:1],np.zeros(1));print('PAPER_EMPTY_TARGET_FALLBACK',target,seed,flush=True)
    else:m=HistGradientBoostingRegressor(max_iter=200,learning_rate=.05,max_leaf_nodes=leaves,min_samples_leaf=50,l2_regularization=l2,random_state=seed,early_stopping=False).fit(xtrain[keep],targets[target][keep])
    one.append(m)
   models.append(one)
  trained[key]=models;joblib.dump(models,OUT/'models'/f'{key}.joblib');preds={e['token']:np.mean([[model.predict(cache[e['token']][0]) for model in ms] for ms in models],axis=0) for e in valrows}
  for tau,limit in itertools.product([0.,.005,.01,.02],[0.,.005]):
   selected={e['token']:choose(preds[e['token']],tau,limit) for e in valrows};metrics={k:float(np.nanmean([cache[e['token']][1][k][selected[e['token']]] for e in valrows])) for k in TARGETS};passing=metrics['quality']>valbaseline['quality'] and metrics['regret']<=valbaseline['regret'] and metrics['native']>=valbaseline['native']-.01;candidates.append(dict(model=key,tau=tau,regret_limit=limit,metrics=metrics,passes=passing))
  print('PAPER_TRAINED',key,flush=True)
 passing=[v for v in candidates if v['passes']];selected=max(passing,key=lambda v:(v['metrics']['quality'],-v['metrics']['regret'])) if passing else dict(model='identity',tau=0.,regret_limit=0.,metrics=valbaseline,passes=False)
 # Frozen validation-only fixed-profile comparator.
 n=len(cache[valrows[0]['token']][1]['quality']);fixedmetrics={k:np.nanmean(np.array([cache[e['token']][1][k] for e in valrows]),axis=0) for k in TARGETS};passingfixed=(fixedmetrics['quality']>valbaseline['quality'])&(fixedmetrics['regret']<=valbaseline['regret'])&(fixedmetrics['native']>=valbaseline['native']-.01);fixed=int(np.argmax(np.where(passingfixed,fixedmetrics['quality'],-np.inf))) if passingfixed.any() else 0
 selection=dict(selected=selected,fixed_profile_index=fixed,validation_baseline=valbaseline,all_validation_candidates=candidates,seeds=SEEDS,train_logs=sorted({e['log'] for e in trainrows}),validation_logs=sorted({e['log'] for e in valrows}),frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),models_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'models').glob('*.joblib')},protocol_sha256=hashlib.sha256((OUT/'PRECOMMIT.json').read_bytes()).hexdigest());dump(OUT/'selection.json',selection);return selection


def main():
 while not (OUT/'data/manifest.json').exists():time.sleep(10)
 rows=json.loads((OUT/'data/manifest.json').read_text())['scenes'];trainval=[e for e in rows if e['split']!='test']
 while not all((OUT/'scenes'/e['token']/'DONE.json').exists() and (OUT/'oracle'/e['split']/f"{e['token']}.npz").exists() for e in trainval):time.sleep(15)
 selection=json.loads((OUT/'selection.json').read_text()) if (OUT/'selection.json').exists() else train(rows)
 modelkey=selection['selected']['model'];models=joblib.load(OUT/'models'/f'{modelkey}.joblib') if modelkey!='identity' else None;predfolder=OUT/'predictions/test';predfolder.mkdir(exist_ok=True,parents=True);testrows=[e for e in rows if e['split']=='test'];pending=testrows.copy()
 while pending:
  progress=False
  for e in pending[:]:
   path=predfolder/f"{e['token']}.npz"
   if path.exists():pending.remove(e);continue
   if not (OUT/'scenes'/e['token']/'DONE.json').exists():continue
   z=np.load(OUT/'scenes'/e['token']/'profiles.npz');x=input_features(z);n=int(z['common_count']);s=z['scores'][:n];prediction=np.mean([[m.predict(x) for m in ms] for ms in models],axis=0) if models is not None else np.zeros((3,n));adaptive=choose(prediction,selection['selected']['tau'],selection['selected']['regret_limit']) if models else 0;fixed=selection['fixed_profile_index'];randomindex=int(np.random.default_rng(int(hashlib.sha256(e['token'].encode()).hexdigest()[:8],16)).integers(n));sd=s.std(1).clip(1e-6);normalized=(s-s.mean(1,keepdims=True))/sd[:,None];ensemble=normalized.mean(0);rz=np.load(OUT/'scenes'/e['token']/'random_profiles.npz');rs=rz['scores'];randomensemble=((rs-rs.mean(1,keepdims=True))/rs.std(1,keepdims=True).clip(1e-6)).mean(0);methods=['original','fixed','adaptive','random_profile','mean_ensemble','random_mask_ensemble'];scores=np.array([s[0],s[fixed],s[adaptive],s[randomindex],ensemble,randomensemble]);tmp=path.with_suffix('.partial')
   with tmp.open('wb') as f:np.savez_compressed(f,methods=np.array(methods),scores=scores,adaptive_index=np.array(adaptive),fixed_index=np.array(fixed),random_index=np.array(randomindex),adaptive_visibility=z['profiles'][adaptive],top_regions=z['top_regions'],selection_sha256=np.array(hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest()))
   tmp.replace(path);pending.remove(e);progress=True;print('PAPER_FROZEN_TEST_PREDICTION',e['token'],adaptive,flush=True)
  if not progress:time.sleep(10)
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in predfolder.glob('*.npz')};assert len(hashes)==len(testrows);dump(OUT/'TEST_PREDICTIONS_DONE.json',dict(scenes=len(testrows),prediction_sha256=hashes,selection_sha256=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))

if __name__=='__main__':main()
