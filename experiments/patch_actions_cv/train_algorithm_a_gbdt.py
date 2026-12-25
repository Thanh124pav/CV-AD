"""Independent nonlinear visual reranker controls with top-1 LambdaRank."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,dump
sys.path.insert(0,str(RUN/'python_deps'))


def main():
    import joblib
    import lightgbm as lgb
    import numpy as np
    import torch
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits
    from train_algorithm_a import load_data,aggregate,metrics
    from src.cv_algorithms.trajectory_reranker import calibrated_blend
    torch.set_num_threads(2)
    threadpool_limits(4)
    rows=load_data()
    tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val']
    rng=np.random.default_rng(20261225)
    global_pca=PCA(n_components=16,svd_solver='randomized',random_state=11)
    local_pca=PCA(n_components=24,svd_solver='randomized',random_state=11)
    global_pca.fit(np.stack([r['global_'].numpy() for r in tr]))
    sampled_local=np.concatenate([r['local'][rng.choice(len(r['y']),32,replace=False)].numpy().astype('float32') for r in tr])
    local_pca.fit(sampled_local)
    joblib.dump(dict(global_pca=global_pca,local_pca=local_pca),RUN/'gbdt_pca.joblib')
    def xfeatures(row):
        glob=global_pca.transform(row['global_'].numpy()[None])[0]
        local=local_pca.transform(row['local'].numpy().astype('float32'))
        return np.concatenate([row['numeric'].numpy(),np.broadcast_to(glob,(len(local),len(glob))),local],axis=1).astype('float32')
    xx=[];yy=[];groups=[]
    for row in tr:
        y=row['y'].numpy();orig=row['original'].numpy()
        ids=np.unique(np.r_[rng.choice(len(y),min(128,len(y)),replace=False),np.flatnonzero(row['native'].numpy()),
                            np.argsort(y)[-32:],np.argsort(y)[:16],np.argsort(orig)[-16:]])
        xx.append(xfeatures(row)[ids]);yy.append(y[ids]);groups.append(len(ids))
    x=np.concatenate(xx);y=np.concatenate(yy)
    xv=np.concatenate([xfeatures(r) for r in va]);yv=np.concatenate([r['y'].numpy() for r in va]);vg=[len(r['y']) for r in va]
    baseline=aggregate([metrics(r['original'].numpy(),r['y'].numpy(),r['components'].numpy(),r['sources']) for r in va])
    candidates=[]
    for kind in ['regression','rank']:
        name='gbdt_'+kind;folder=RUN/name;folder.mkdir(exist_ok=True)
        params=dict(n_estimators=400,num_leaves=31,max_depth=-1,learning_rate=.04,
                    min_child_samples=80,reg_lambda=2.,n_jobs=4,random_state=11,verbosity=-1,deterministic=True)
        if kind=='regression':
            model=lgb.LGBMRegressor(objective='huber',**params)
            model.fit(x,y,eval_set=[(xv,yv)],callbacks=[lgb.early_stopping(40,verbose=False)])
        else:
            model=lgb.LGBMRanker(objective='lambdarank',label_gain=list(range(16)),lambdarank_truncation_level=10,**params)
            model.fit(x,np.clip((y*15).astype('int32'),0,15),group=groups,
                      eval_set=[(xv,np.clip((yv*15).astype('int32'),0,15))],eval_group=[vg],eval_at=[1,5],
                      callbacks=[lgb.early_stopping(40,verbose=False)])
        joblib.dump(model,folder/'model.joblib')
        scores=model.predict(xv);offset=0;per_alpha={a:[] for a in [0.,.05,.1,.2,.35,.5,.75,1.]}
        for row in va:
            n=len(row['y']);p=torch.from_numpy(scores[offset:offset+n]).float();offset+=n
            for alpha in per_alpha:
                blended=calibrated_blend(row['original'],p,row['original'][row['native']],p[row['native']],alpha)
                per_alpha[alpha].append(dict(token=row['token'],session=row['session'],**metrics(blended.numpy(),row['y'].numpy(),row['components'].numpy(),row['sources'])))
        validation={str(a):dict(mean=aggregate(v),per_scene=v) for a,v in per_alpha.items()}
        eligible=[]
        for alpha,record in validation.items():
            m=record['mean']
            if m['invalid']<=baseline['invalid']+1e-9 and m['quality']>=baseline['quality']-.005 and m['native']>=baseline['native']-.005:
                eligible.append((m['pdms'],m['quality'],float(alpha)))
        chosen=max(eligible)
        config=dict(name=name,kind='lightgbm',alpha=chosen[2],metrics=validation[str(chosen[2])]['mean'],
                    pca_path=str(RUN/'gbdt_pca.joblib'),model_path=str(folder/'model.joblib'),seed=11,
                    best_iteration=int(model.best_iteration_),train_scenes=len(tr),val_scenes=len(va),test_labels_loaded=False)
        dump(folder/'selection.json',config);dump(folder/'validation.json',validation)
        candidates.append(config)
        print(name,config,flush=True)
    candidates.sort(key=lambda v:(v['metrics']['pdms'],v['metrics']['quality']),reverse=True)
    dump(RUN/'gbdt_selection.json',dict(selected=candidates[0],candidates=candidates,baseline_validation=baseline))


if __name__=='__main__':main()
