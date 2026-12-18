"""Same pair/label/scene denominator for original DrivoR and GTRS-Aug errors.
Only old test scenes; excludes both native subsets. No fresh labels opened.
"""
from common import *
from report import estimate
import collections

def run():
 records=[];audit=[]
 for e in ROWS:
  if e['split']!='test':continue
  t=e['token'];b=np.load(OLD/'candidate_bank'/f'{t}.npz');o=np.load(OLD/'metrics'/f'{t}_oracle.npz');go=np.load(OLD/'cross_bank'/f'{t}_oracle.npz');g=np.load(OLD/'cross_bank'/f'{t}_gtrs.npz');d=np.load(OLD/'cross_bank'/f'{t}_drivor.npz');assert np.array_equal(b['sources'],g['sources']);assert np.allclose(o['oracle'],go['oracle'],equal_nan=True);assert np.allclose(o['components'],go['components'],equal_nan=True)
  keep=np.isfinite(o['oracle'])&~np.isin(g['sources'],['native','gtrs_native_top64']);y=o['oracle'][keep];c=o['components'][keep];scores={'DrivoR':d['drivor_score'][keep],'GTRS-Aug':g['gtrs_score'][keep]};assert all(np.isfinite(s).all() for s in scores.values());i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];eligible=abs(dy)>1e-6;valid=np.prod(c[:,:4],axis=-1)==1
  groups={'all_ooc':eligible,'both_fully_valid':eligible&valid[i]&valid[j],'different_multiplicative':eligible&(c[i,:4]!=c[j,:4]).any(-1),'one_fully_valid_other_not':eligible&(valid[i]!=valid[j])}
  audit.append(dict(token=t,log=e['log'],shared_candidates=int(keep.sum()),labelled_candidates=int(np.isfinite(o['oracle']).sum()),canonical_score_agreement=True))
  for model,s in scores.items():
   ds=s[i]-s[j];tie=abs(ds)<1e-8;strictwrong=(ds*dy<0)&~tie;error=np.where(tie,.5,strictwrong.astype(float))
   for group,take in groups.items():
    if not take.any():continue
    records.append(dict(token=t,log=e['log'],model=model,group=group,pairs=int(take.sum()),strict_errors=int(strictwrong[take].sum()),ties=int(tie[take].sum()),error=float(error[take].mean()),strict_error_rate=float(strictwrong[take].mean()),tie_rate=float(tie[take].mean())))
 summary={}
 for model in ['DrivoR','GTRS-Aug']:
  for group in groups:
   take=[x for x in records if x['model']==model and x['group']==group];n=sum(x['pairs'] for x in take);summary[f'{model}/{group}']=dict(error=estimate([x['error'] for x in take],[x['log'] for x in take]),strict_error=estimate([x['strict_error_rate'] for x in take],[x['log'] for x in take]),tie_rate=estimate([x['tie_rate'] for x in take],[x['log'] for x in take]),pairs=n,pair_weighted_error=sum(x['error']*x['pairs'] for x in take)/n)
 # Equal model weight within scene, then equal scene weight; never a claim about all scorers.
 for group in groups:
  byscene=collections.defaultdict(list);logs={}
  for x in records:
   if x['group']==group:byscene[x['token']].append(x['error']);logs[x['token']]=x['log']
  assert all(len(x)==2 for x in byscene.values());summary[f'two_scorer_mean/{group}']=dict(error=estimate([np.mean(x) for x in byscene.values()],[logs[t] for t in byscene]))
 paired={}
 for group in groups:
  a={x['token']:x for x in records if x['model']=='DrivoR' and x['group']==group};bb={x['token']:x for x in records if x['model']=='GTRS-Aug' and x['group']==group};assert a.keys()==bb.keys();paired[group]=estimate([a[t]['error']-bb[t]['error'] for t in a],[a[t]['log'] for t in a])
 result=dict(summary=summary,drivor_minus_gtrs=paired,per_scene=records,audit=audit,scope='Original checkpoints only, shared OOC candidates excluding both native subsets; same canonical 4s raw single-stage PDMS labels and pairs. Equal weight per scene; two-model mean is descriptive of these two checkpoints, not universal. Oracle ties excluded, predicted ties half error. Both fully valid = product of first four oracle multiplicative components equals 1. Different multiplicative is any difference in these components. Old test 39 scenes/3 logs. SparseDriveV2 OOC scoring remains unavailable. GTRS-Aug teacher is not verified identical to TOAD Table V checkpoint.')
 dump(R/'metrics/cross_scorer_error_rates.json',result)
 lines=['# Lỗi xếp hạng trên cùng tập OOC',result['scope'],'','| Scorer | Cả hai fully valid | Khác multiplicative | Toàn bộ OOC |','|---|---:|---:|---:|']
 for model in ['DrivoR','GTRS-Aug','two_scorer_mean']:
  cells=[]
  for group in ['both_fully_valid','different_multiplicative','all_ooc']:
   v=summary[f'{model}/{group}']['error'];cells.append(f"{100*v['mean']:.2f}% (N={v['n']})")
  lines.append('| '+model+' | '+' | '.join(cells)+' |')
 lines+=['','CI, eligible pair counts, ties và paired model differences nằm trong metrics/cross_scorer_error_rates.json. Con số DrivoR 42.10% trước đó dùng tập OOC riêng của DrivoR; ở đây dùng tập chung để so sánh công bằng. Không suy ra nguyên nhân do kiểu train từ hai architecture khác nhau.']
 (R/'CROSS_SCORER_ERROR_RATES.md').write_text('\n'.join(lines)+'\n');print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':torch.set_num_threads(1);run()
