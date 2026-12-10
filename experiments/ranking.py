import numpy as np
from scipy.stats import kendalltau,spearmanr

def rank_metrics(score,oracle,sources,distance=None):
    score=np.asarray(score);oracle=np.asarray(oracle);sources=np.asarray(sources)
    valid=np.isfinite(score)&np.isfinite(oracle);score=score[valid];oracle=oracle[valid];sources=sources[valid]
    if distance is not None:distance=np.asarray(distance)[valid]
    native=sources=='native';new=~native
    i,j=np.triu_indices(len(score),1); delta=oracle[i]-oracle[j]; pred=score[i]-score[j]
    eligible=np.abs(delta)>1e-6
    correct=np.where(np.abs(pred)<=1e-8,.5,(pred*delta>0).astype(float))
    out={}
    sets={'native':native[i]&native[j],'new':new[i]&new[j],'mixed':native[i]!=native[j],'all':np.ones(len(i),bool)}
    if distance is not None:
        for lo,hi in [(0,.25),(.25,1),(1,2),(2,5),(5,np.inf)]:
            inside=(distance>=lo)&(distance<hi)&new
            sets[f'distance_{lo}_{hi}']=inside[i]&inside[j]
    for name,mask in sets.items():
        take=mask&eligible
        out[name+'_pairs']=int(take.sum());out[name+'_oracle_ties']=int((mask&~eligible).sum())
        out[name+'_acc']=float(correct[take].mean()) if take.any() else float('nan')
    out['regret']=float(oracle.max()-oracle[np.argmax(score)])
    out['selected_oracle']=float(oracle[np.argmax(score)])
    for name,mask in [('native',native),('new',new),('all',np.ones(len(score),bool))]:
        x,y=score[mask],oracle[mask]
        out[name+'_count']=int(mask.sum())
        out[name+'_regret']=float(y.max()-y[x.argmax()]) if len(y) else float('nan')
        out[name+'_tau']=float(kendalltau(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else float('nan')
        out[name+'_spearman']=float(spearmanr(x,y).statistic) if len(x)>1 and np.ptp(x)>0 and np.ptp(y)>0 else float('nan')
    return out

def new_acc_fast(score,oracle,source):
    mask=(np.asarray(source)!='native')&np.isfinite(score)&np.isfinite(oracle);s=score[mask];y=oracle[mask]
    i,j=np.triu_indices(len(s),1);dy=y[i]-y[j];ds=s[i]-s[j];ok=np.abs(dy)>1e-6
    return float(np.where(np.abs(ds[ok])<1e-8,.5,(dy[ok]*ds[ok]>0).astype(float)).mean()) if ok.any() else float('nan')
