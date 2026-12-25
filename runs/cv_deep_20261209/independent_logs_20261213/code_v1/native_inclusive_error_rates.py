"""Original-scorer error when native candidates are included. Fixed scoring context.
All pair subsets require two fully-valid oracle trajectories with unequal quality.
"""
from common import *
from report import estimate
import collections

def run():
 records=[];counts=[]
 for e in ROWS:
  if e['split']!='test':continue
  t=e['token'];b=np.load(OLD/'candidate_bank'/f'{t}.npz');o=np.load(OLD/'metrics'/f'{t}_oracle.npz');g=np.load(OLD/'cross_bank'/f'{t}_gtrs.npz');d=np.load(OLD/'cross_bank'/f'{t}_drivor.npz');go=np.load(OLD/'cross_bank'/f'{t}_oracle.npz');assert np.allclose(o['oracle'],go['oracle'],equal_nan=True);assert np.array_equal(b['sources'],g['sources']);keep=np.isfinite(o['oracle']);y=o['oracle'][keep];c=o['components'][keep];src=b['sources'][keep];scores={'DrivoR':d['drivor_score'][keep],'GTRS-Aug':g['gtrs_score'][keep]};i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];valid=np.prod(c[:,:4],axis=-1)==1;eligible=(abs(dy)>1e-6)&valid[i]&valid[j];ooc=~np.isin(src,['native','gtrs_native_top64']);union_native=~ooc
  counts.append(dict(token=t,labelled=int(keep.sum()),shared_ooc=int(ooc.sum()),native_union=int(union_native.sum())))
  for model,s in scores.items():
   assert np.isfinite(s).all();native=src==('native' if model=='DrivoR' else 'gtrs_native_top64');ds=s[i]-s[j];tie=abs(ds)<1e-8;error=np.where(tie,.5,(ds*dy<0).astype(float));groups={'all_labelled_pairs':np.ones(len(i),bool),'shared_ooc_only':ooc[i]&ooc[j],'native_union_only':union_native[i]&union_native[j],'native_union_vs_ooc':union_native[i]!=union_native[j],'own_native_only':native[i]&native[j]}
   for scope,mask in groups.items():
    take=eligible&mask
    if take.any():records.append(dict(token=t,log=e['log'],model=model,scope=scope,error=float(error[take].mean()),tie_rate=float(tie[take].mean()),pairs=int(take.sum())))
 summary={}
 for model in scores:
  for scope in groups:
   take=[x for x in records if x['model']==model and x['scope']==scope];pairs=sum(x['pairs'] for x in take);summary[f'{model}/{scope}']=dict(error=estimate([x['error'] for x in take],[x['log'] for x in take]),ties=estimate([x['tie_rate'] for x in take],[x['log'] for x in take]),pairs=pairs,pair_weighted_error=sum(x['error']*x['pairs'] for x in take)/pairs if pairs else None)
 for scope in ['all_labelled_pairs','shared_ooc_only','native_union_only','native_union_vs_ooc']:
  by=collections.defaultdict(list);logs={}
  for x in records:
   if x['scope']==scope:by[x['token']].append(x['error']);logs[x['token']]=x['log']
  assert all(len(x)==2 for x in by.values());summary[f'two_scorer_mean/{scope}']=dict(error=estimate([np.mean(v) for v in by.values()],[logs[t] for t in by]))
 old=json.loads((R/'metrics/cross_scorer_error_rates.json').read_text())['summary']
 for model in ['DrivoR','GTRS-Aug','two_scorer_mean']:assert abs(summary[f'{model}/shared_ooc_only']['error']['mean']-old[f'{model}/both_fully_valid']['error']['mean'])<1e-12
 result=dict(summary=summary,per_scene=records,candidate_counts=counts,scope='Same fixed scoring context and canonical oracle, old test 39 scenes/3 logs; fully valid iff product of first four oracle multiplicative components is 1; oracle ties excluded, scorer ties half error. all_labelled_pairs includes own-native, other-model-native and shared OOC; equal weight per scene. Own-native-only compares different native sets and eligible scenes for the two models; do not interpret a difference as a causal OOC effect. GTRS native subset is top64, not its whole 8192 vocabulary. No fresh labels accessed.')
 dump(R/'metrics/native_inclusive_error_rates.json',result);lines=['# Khi gộp native và OOC',result['scope'],'','| Tập cặp (hai đường đều fully valid) | DrivoR | GTRS-Aug | Trung bình hai scorer |','|---|---:|---:|---:|']
 for scope in ['shared_ooc_only','native_union_only','native_union_vs_ooc','all_labelled_pairs']:
  cells=[]
  for model in ['DrivoR','GTRS-Aug','two_scorer_mean']:
   v=summary[f'{model}/{scope}']['error'];cells.append(f"{100*v['mean']:.2f}% (N={v['n']})")
  lines.append('| '+scope+' | '+' | '.join(cells)+' |')
 lines+=['','Own-native-only rates and all CIs/pair counts are in metrics/native_inclusive_error_rates.json. Native union means either model’s native subset in this bank; comparison uses the same pairs across scorers.']
 (R/'NATIVE_INCLUSIVE_ERROR_RATES.md').write_text('\n'.join(lines)+'\n')
 for key,v in summary.items():print(key,'error_percent',round(v['error']['mean']*100,4),'n',v['error']['n'],'log_ci',[round(x*100,2) for x in v['error'].get('log_ci',[])],'pairs',v.get('pairs'))
 print('candidate counts',counts[0],flush=True)
if __name__=='__main__':torch.set_num_threads(1);run()
