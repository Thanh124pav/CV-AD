"""Pure k-way score Mobius ablation, beyond active-count / beyond-pairs labels."""
from multipatch_labels import *

def components(scores,profiles):
 levels=np.unique(profiles);l=len(levels);zero=int(np.flatnonzero(levels==0)[0]);coords=np.searchsorted(levels,profiles);flat=np.ravel_multi_index(coords.T,(l,)*5);ordered=np.empty_like(scores,dtype='float64');ordered[flat]=scores;grid=ordered.reshape((l,)*5+(scores.shape[1],));mobius=grid.copy()
 for axis in range(5):
  null=np.take(mobius,[zero],axis=axis).copy();mobius=mobius-null;sl=[slice(None)]*6;sl[axis]=slice(zero,zero+1);mobius[tuple(sl)]=null
 return mobius.reshape(scores.shape)[flat]

@torch.inference_mode()
def main():
 dest=OUT/'pure_order';dest.mkdir(exist_ok=True);rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];records=[]
 # Score-space synthetic recovery, not just accuracy-space ANOVA.
 v=np.array(list(itertools.product([-1.,0.,1.],repeat=5)));s=(2+v[:,0]+3*v[:,0]*v[:,1]*v[:,2])[:,None];m=components(s,v)[:,0];expected=np.zeros(len(v));a=np.count_nonzero(v,axis=1);expected[a==0]=2;expected[(a==1)&(v[:,0]!=0)]=v[(a==1)&(v[:,0]!=0),0];take=(a==3)&(v[:,:3]!=0).all(1);expected[take]=3*np.prod(v[take,:3],axis=1);assert np.allclose(m,expected)
 for n,e in enumerate(rows):
  token=e['token'];path=dest/f'{token}.npz';lab=np.load(OUT/'labels'/f'{token}.npz');profiles=lab['profiles'];active=lab['active_count'];p=np.load(ROOT/'scenes'/token/'profiles.npz');scores=p['scores'][lab['source_indices']]
  if not path.exists():
   c=components(scores,profiles);without=scores.astype('float64')-c;without[active==0]=scores[active==0];g=np.load(ROOT/'oracle'/e['split']/f'{token}.npz');b=np.load(ROOT/'banks'/f'{token}.npz');null=metrics_gpu(without,g['oracle'],g['components'],b['sources']);actual=np.load(OLD_DISC/'metrics'/f'{token}.npz')['quality'][lab['source_indices']];delta=actual-null['quality'];delta[active==0]=0;ids=p['diverse_ids'];center=c[:,ids]-c[:,ids].mean(1,keepdims=True);scale=max(float(scores[0,ids].std()),1e-3);save(path,pure_order_quality_effect=delta,pure_score_response=np.sqrt(np.mean(center**2,axis=1))/scale,null_quality=null['quality'])
  z=np.load(path)
  for k in [2,3,4,5]:
   mask=(active==k)&np.isfinite(z['pure_order_quality_effect']);helpful=mask&(z['pure_order_quality_effect']>=.005);safehelpful=helpful&lab['useful'];records.append(dict(token=token,log=e['log'],split=e['split'],order=k,eligible=int(mask.sum()),pure_helpful=int(helpful.sum()),pure_harmful=int(np.sum(mask&(z['pure_order_quality_effect']<=-.005))),safe_helpful=int(safehelpful.sum()),maximum_safe_helpful=float(np.max(np.where(safehelpful,z['pure_order_quality_effect'],0))),mean_abs_score_component=float(np.mean(z['pure_score_response'][mask])) if np.any(mask) else None))
  print('PURE_ORDER',n+1,token,flush=True)
 groups=[]
 for split in ['train','val','test']:
  for k in [2,3,4,5]:
   rs=[x for x in records if x['split']==split and x['order']==k];groups.append(dict(split=split,order=k,eligible_profiles=sum(x['eligible'] for x in rs),pure_helpful_profiles=sum(x['pure_helpful'] for x in rs),safe_helpful_profiles=sum(x['safe_helpful'] for x in rs),scenes_with_safe_helpful=sum(x['safe_helpful']>0 for x in rs),logs_with_safe_helpful=len({x['log'] for x in rs if x['safe_helpful']>0})))
 dump(dest/'RESULTS.json',dict(scope='Exact anchored score Mobius component for all active patchsubset, quality effect comparing actual scoring with that component removed. Identifies pure k-way score effect, not merely k active patches. Synthetic score3-way check passed. Intervention remains artificial and test opened only after frozen prediction gate; mechanism analyses exploratory.',groups=groups,per_scene=records));dump(dest/'DONE.json',dict(scenes=len(rows)));print('PURE_ORDER_DONE',flush=True)

if __name__=='__main__':main()
