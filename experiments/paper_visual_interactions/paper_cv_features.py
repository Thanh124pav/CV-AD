"""Inference-available profile features; oracle metrics are a separate routine."""
from common import *
OUT=R/'paper_visual_interactions_20261211'

def input_features(z):
 n=int(z['common_count']);profiles=z['profiles'][:n];s=z['scores'][:n].astype('float64');l=z['logits'][:n].astype('float64');p=np.exp(-np.logaddexp(0,-l));base=z['baseline'].astype('float64');ids=z['diverse_ids'];delta=s-base[None];center=delta[:,ids]-delta[:,ids].mean(1,keepdims=True);risk=(-np.logaddexp(0,-l[:,:,:3])*np.array([10,13,6])).sum(-1);quality=s-risk;out=[profiles,profiles**2,np.stack([profiles[:,i]*profiles[:,j] for i in range(5) for j in range(i+1,5)],1),np.broadcast_to(z['descriptor'],(n,len(z['descriptor'])))];out += [p.mean(1),p.std(1),p[:,ids].mean(1),p[:,ids].std(1),np.quantile(delta,[0,.1,.5,.9,1],axis=1).T,np.quantile(s,[0,.1,.5,.9,1],axis=1).T,np.c_[center.std(1),center.max(1),center.min(1),risk[:,ids].mean(1),risk[:,ids].std(1),quality[:,ids].mean(1),quality[:,ids].std(1)]];x=np.concatenate(out,axis=1).astype('float32');assert np.isfinite(x).all();return x

def all_metrics(scores,y,c,sources):
 scores=np.asarray(scores);native=np.asarray(sources)=='native';valid=np.prod(c[:,:4],axis=1)==1;qualitymask=(~native)&valid
 def pairacc(mask):
  take=np.flatnonzero(mask);i,j=np.triu_indices(len(take),1);dy=y[take[i]]-y[take[j]];ok=abs(dy)>1e-6;i=take[i[ok]];j=take[j[ok]];dy=dy[ok]
  if not len(i):return np.full(len(scores),np.nan)
  result=[]
  for block in np.array_split(scores,max(1,int(np.ceil(len(scores)/16)))):
   d=block[:,i]-block[:,j];result.extend(np.where(abs(d)<1e-8,.5,d*dy[None]>0).mean(1))
  return np.array(result)
 chosen=scores.argmax(1);return dict(quality=pairacc(qualitymask),native=pairacc(native),ooc=pairacc(~native),regret=y.max()-y[chosen],pdms=y[chosen],zero=(np.prod(c[chosen,:4],axis=1)==0).astype(float))

def teacher(e):
 z=np.load(OUT/'scenes'/e['token']/'profiles.npz');n=int(z['common_count']);gt=np.load(OUT/'oracle'/e['split']/f"{e['token']}.npz");b=np.load(OUT/'banks'/f"{e['token']}.npz");metrics=all_metrics(z['scores'][:n],gt['oracle'],gt['components'],b['sources']);return z,input_features(z),metrics
