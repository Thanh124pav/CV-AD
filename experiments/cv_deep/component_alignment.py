"""Separate score-target mismatch and component prediction errors from CV failure.
Oracle-filled scores are DIAGNOSTIC upper bounds, never inference methods.
"""
from common import *
from scipy.special import expit
from scipy.stats import spearmanr
from report import estimate
results=[];components=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_progress','time_to_collision_within_bound','comfort'];columns=[0,1,2,4,5,7]
# Actual portable DEFAULT_DRIVOR_OVERRIDES (10,13,6,15,14,2), audited against every stored original score.
def combine(p):
 return 10*np.log(np.maximum(p[:,0],1e-8))+13*np.log(np.maximum(p[:,1],1e-8))+6*np.log(np.maximum(p[:,2],1e-8))+np.log(np.maximum(15*p[:,3]+14*p[:,4]+2*p[:,5],1e-8))
for e in ROWS:
 token=e['token'];b=np.load(OLD/'candidate_bank'/f'{token}.npz');o=np.load(OLD/'metrics'/f'{token}_oracle.npz');keep=np.isfinite(o['oracle']);y=o['oracle'][keep];c=o['components'][keep];src=b['sources'][keep];s=b['baseline'][keep];z=np.load(OLD/'metrics'/f'{token}_original_components.npz');pred=np.stack([expit(z[k][keep]) for k in components],-1);oracle=c[:,columns];reconstructed=combine(pred)
 assert np.allclose(reconstructed,s,atol=1e-4),np.max(abs(reconstructed-s))
 oracle_formula=combine(oracle);i,j=np.triu_indices(len(y),1);eligible=(src[i]!='native')&(src[j]!='native')&(abs(y[i]-y[j])>1e-6);wrong=(s[i]-s[j])*(y[i]-y[j])<0;aligned_delta=oracle_formula[i]-oracle_formula[j];disagree=(aligned_delta*(y[i]-y[j])<0);alignedtie=abs(aligned_delta)<1e-6
 row=dict(token=token,log=e['log'],split=e['split'],official_ooc=pair_accuracy(s,y,src),aligned_oracle_formula_ooc=pair_accuracy(s,oracle_formula,src),target_order_disagreement=float(disagree[eligible].mean()),canonical_wrong_target_disagreement_fraction=float(disagree[eligible&wrong].mean()) if (eligible&wrong).any() else np.nan,canonical_wrong_aligned_tie_fraction=float(alignedtie[eligible&wrong].mean()) if (eligible&wrong).any() else np.nan,oracle_filled_score_vs_official=pair_accuracy(oracle_formula,y,src))
 for k,col in enumerate(columns):
  fixed=pred.copy();fixed[:,k]=oracle[:,k];row['oracle_replace_'+components[k]]=pair_accuracy(combine(fixed),y,src)-pair_accuracy(s,y,src);row['mae_'+components[k]]=float(abs(pred[:,k]-oracle[:,k]).mean())
  if np.ptp(oracle[:,k]) and np.ptp(pred[:,k]):row['rho_'+components[k]]=float(spearmanr(pred[:,k],oracle[:,k]).statistic)
 # Exact canonical recomposition with oracle missing components: how much is left
 # if the 6 actually predicted components are used with the evaluator's formula?
 canonical_recomposed=np.prod(pred[:,:3],axis=-1)*c[:,3]*(5*pred[:,3]+5*pred[:,4]+2*c[:,6]+pred[:,5])/13
 row['predicted_shared_plus_oracle_missing_ooc']=pair_accuracy(canonical_recomposed,y,src)
 results.append(row)
summary={}
for split in ['train','val','test']:
 rows=[x for x in results if x['split']==split];keys=sorted({k for x in rows for k,v in x.items() if isinstance(v,(float,int))})
 summary[split]={k:estimate([x.get(k,np.nan) for x in rows],[x['log'] for x in rows]) for k in keys}
dump(R/'metrics/component_alignment.json',dict(per_scene=results,summary=summary,scope='Original DrivoR predicts six components; official v2 raw target also includes traffic-light/lane terms and different comfort weighting. Oracle replacement is diagnostic only.'))
print('COMPONENT_ALIGNMENT',json.dumps(summary['test'],indent=2),flush=True)
