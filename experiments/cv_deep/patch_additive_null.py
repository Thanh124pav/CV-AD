"""Separate true score non-additivity from nonlinear accuracy/ranking arithmetic."""
from patch_interaction_bruteforce import *

@torch.inference_mode()
def main():
 dest=OUT/'additive_null';dest.mkdir(exist_ok=True);(dest/'scenes').mkdir(exist_ok=True);rows=json.loads((ROOT/'data/manifest.json').read_text())['scenes'];summary=[];records=[]
 for ei,e in enumerate(rows):
  token=e['token'];path=dest/'scenes'/f'{token}.npz';p=np.load(ROOT/'scenes'/token/'profiles.npz');scores=p['scores'];v=p['profiles'];base=scores[0];lookup={tuple(a):i for i,a in enumerate(v)};take=np.arange(len(v)) if e['dense5'] else np.flatnonzero(np.isin(v,[-1.,0.,1.]).all(1));profiles=v[take];z=np.load(OUT/'metrics'/f'{token}.npz')
  if not path.exists():
   additive=np.broadcast_to(base,(len(profiles),len(base))).copy()
   for f in range(5):
    for level in np.unique(profiles[:,f]):
     if level==0:continue
     single=np.zeros(5);single[f]=level;additive[profiles[:,f]==level]+=scores[lookup[tuple(single)]]-base
   g=np.load(ROOT/'oracle'/e['split']/f'{token}.npz');b=np.load(ROOT/'banks'/f'{token}.npz');metrics=metrics_gpu(additive,g['oracle'],g['components'],b['sources']);ids=p['diverse_ids'];res=(scores[take][:,ids]-additive[:,ids]);res-=res.mean(1,keepdims=True);scale=max(float(base[ids].std()),1e-3);save(path,indices=take,**metrics,score_residual_response=np.sqrt(np.mean(res**2,axis=1))/scale)
  null=np.load(path);actualq=z['quality'][take];baseline=z['quality'][0];nq=null['quality'];eligible=np.isfinite(baseline);active=np.count_nonzero(profiles,axis=1);multi=active>=2;guard=(z['regret'][take]<=z['regret'][0]+1e-8)&(z['zero'][take]<=z['zero'][0]);guard &= z['native'][take]>=z['native'][0]-.01 if np.isfinite(z['native'][0]) else True;nullguard=(null['regret']<=null['regret'][0]+1e-8)&(null['zero']<=null['zero'][0]);nullguard &= null['native']>=null['native'][0]-.01 if np.isfinite(null['native'][0]) else True
  if eligible:
   actualbest=int(np.argmax(np.where(guard,actualq,-np.inf)));nullbest=int(np.argmax(np.where(nullguard,nq,-np.inf)));summary.append(dict(token=token,log=e['log'],split=e['split'],actual_oracle_gain=float(actualq[actualbest]-baseline),actual_gain_at_additive_oracle_choice=float(actualq[nullbest]-baseline),additive_oracle_gain=float(nq[nullbest]-baseline),mean_actual_minus_additive=float(np.mean(actualq[multi]-nq[multi])),mean_abs_accuracy_difference=float(np.mean(abs(actualq[multi]-nq[multi]))),nonadditive_helps_fraction=float(np.mean((actualq[multi]-nq[multi])>=.005)),nonadditive_hurts_fraction=float(np.mean((actualq[multi]-nq[multi])<=-.005))))
  for index in np.flatnonzero(active==2):
   ab=profiles[index];a,b=np.flatnonzero(ab);sa=np.zeros(5);sa[a]=ab[a];sb=np.zeros(5);sb[b]=ab[b];qa=z['quality'][lookup[tuple(sa)]];qb=z['quality'][lookup[tuple(sb)]];gain=float(actualq[index]-baseline);rescue=bool(eligible and guard[index] and qa<=baseline+1e-6 and qb<=baseline+1e-6 and gain>=.01)
   records.append(dict(token=token,log=e['log'],split=e['split'],feature_a=int(a+1),feature_b=int(b+1),level_a=float(ab[a]),level_b=float(ab[b]),actual_gain=gain,additive_gain=float(nq[index]-baseline),nonadditive_gain=float(actualq[index]-nq[index]),score_residual_response=float(null['score_residual_response'][index]),rescue=rescue,nonadditive_rescue=bool(rescue and actualq[index]-nq[index]>=.005),safe=bool(guard[index])))
  print('ADDITIVE_NULL',ei+1,e['split'],token,flush=True)
 groups={}
 for split in ['train','val','test']:
  ss=[x for x in summary if x['split']==split];rr=[x for x in records if x['split']==split];groups[split]=dict(eligible_scenes=len(ss),rescue_scenes=len({x['token'] for x in rr if x['rescue']}),nonadditive_rescue_scenes=len({x['token'] for x in rr if x['nonadditive_rescue']}),**{k:bootstrap([x[k] for x in ss],[x['log'] for x in ss]) for k in ['actual_oracle_gain','actual_gain_at_additive_oracle_choice','additive_oracle_gain','mean_actual_minus_additive','mean_abs_accuracy_difference','nonadditive_helps_fraction','nonadditive_hurts_fraction']})
 result=dict(scope='Exploratory score-additive null s0+sum(si-si0) using measured isolated edits. This controls apparent accuracy synergy caused solely by nonlinear ranking/pair-accuracy, without assuming a semantic interaction. Oracle choices still use GT. Common243ternary onallscenes;full3125 on48dense.',groups=groups,development_nonadditive_rescue_examples=sorted([x for x in records if x['split']!='test' and x['nonadditive_rescue']],key=lambda x:x['nonadditive_gain'],reverse=True)[:10]);dump(dest/'RESULTS.json',result);dump(dest/'PER_SCENE.json',summary)
 with (dest/'pair_nonadditivity.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 dump(dest/'DONE.json',dict(scenes=300,pair_rows=len(records)));print('ADDITIVE_NULL_DONE',flush=True)

if __name__=='__main__':main()
