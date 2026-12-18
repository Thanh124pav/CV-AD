"""Equal query count, position sets, amplitudes and number of edited patches."""
from patch_interaction_bruteforce import *

def main():
 rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];results=[]
 for e in rows:
  z=np.load(OUT/'metrics'/f"{e['token']}.npz");v=z['profiles'];q=z['quality'];q0=q[0]
  if not np.isfinite(q0):continue
  guard=(z['regret']<=z['regret'][0]+1e-8)&(z['zero']<=z['zero'][0]);guard &= z['native']>=z['native'][0]-.01 if np.isfinite(z['native'][0]) else True;gain=np.where(guard,q-q0,-np.inf);ternary=np.isin(v,[-1.,0.,1.]).all(1);active=np.count_nonzero(v,axis=1);rng=np.random.default_rng(int(hashlib.sha256(e['token'].encode()).hexdigest()[:8],16))
  for k in [2,3,4,5]:
   uniform=(ternary)&(active==k)&((v.min(1)>=0)|(v.max(1)<=0));unif=max(0.,float(gain[uniform].max()));mixtures=[];budget=0
   for subset in itertools.combinations(range(5),k):
    mask=np.zeros(5,bool);mask[list(subset)]=True;eligible=ternary&(active==k)&(np.not_equal(v,0)==mask[None]).all(1)&(v.min(1)<0)&(v.max(1)>0);indices=np.flatnonzero(eligible);assert len(indices)==2**k-2
    # Independently sample2 distinct sign assignments for each same position set.
    draws=np.array([rng.choice(indices,2,replace=False) for _ in range(200)]);mixtures.append(gain[draws].max(1));budget+=2
   mx=np.maximum(np.max(mixtures,axis=0),0);results.append(dict(token=e['token'],log=e['log'],split=e['split'],k=k,budget=budget,uniform_oracle_gain=unif,mixed_budget_matched_expected_oracle_gain=float(mx.mean()),difference=float(mx.mean()-unif)))
 summaries=[]
 for split in ['train','val','test']:
  for k in [2,3,4,5]:
   rs=[x for x in results if x['split']==split and x['k']==k];summaries.append(dict(split=split,k=k,profiles_per_family=rs[0]['budget'],uniform_gain=float(np.mean([x['uniform_oracle_gain'] for x in rs])),mixed_gain=float(np.mean([x['mixed_budget_matched_expected_oracle_gain'] for x in rs])),difference=bootstrap([x['difference'] for x in rs],[x['log'] for x in rs])))
 dump(OUT/'BUDGET_MATCHED.json',dict(scope='Retrospective oracle control, not deployablegain. Compare best allblur/allsharp vs expected best of2mixedsign assignments for every same patchsubset, equal number of evaluated profiles, fixed ternarystrength1. Identity fallback plus original strictguards. 200MonteCarlo resamples per scene averaged before logbootstrap.',summaries=summaries,per_scene=results));print(json.dumps(summaries,indent=2))

if __name__=='__main__':main()
