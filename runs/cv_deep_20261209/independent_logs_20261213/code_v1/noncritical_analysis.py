"""Paired robustness metrics on identical old-test scenes, log-bootstrap intervals."""
from common import *
import fcntl,zipfile
OUT=R/'noncritical_tokens'; META={e['token']:e for e in ROWS}
def main():
 records=[];eligible={};controls=[]
 for path in sorted(OUT.glob('*.npz')):
  t=path.stem;e=META[t]
  if e['split']!='test':continue
  try:z=np.load(path)
  except (EOFError,ValueError,zipfile.BadZipFile):continue
  b=np.load(OLD/'candidate_bank'/f'{t}.npz');o=np.load(OLD/'metrics'/f'{t}_oracle.npz');ids=np.flatnonzero(np.isfinite(o['oracle']));y=o['oracle'][ids];src=b['sources'][ids];base=z['clean'][ids];oo=~np.isin(src,['native','gtrs_native_top64']);valid=np.prod(o['components'][ids,:4],axis=1)==1
  controls.append({'token':t,'noop_max':float(abs(z['noop_drop']-z['clean']).max()),'final_patch_max':float(abs(z['final_patch_zero']-z['clean']).max())})
  for key in z.files:
   if not key.startswith(('drop_','rgb_')):continue
   s=z[key][ids];row=dict(token=t,log=e['log'],variant=key,top1_flip=float(s.argmax()!=base.argmax()),regret_delta=float(y[base.argmax()]-y[s.argmax()]),clean_regret=float(y.max()-y[base.argmax()]),edited_regret=float(y.max()-y[s.argmax()]))
   row['top1_harm_1pp']=float(row['regret_delta']>.01);row['top1_gain_1pp']=float(row['regret_delta']<-.01);row['top1_equal_quality']=float(abs(row['regret_delta'])<=1e-6);row['top1_harm']=float(row['regret_delta']>1e-6);row['top1_gain']=float(row['regret_delta']< -1e-6)
   for name,m in [('all',np.ones(len(ids),bool)),('ooc',oo),('valid',valid),('valid_ooc',valid&oo)]:
    row[name+'_accuracy']=pair_accuracy(s[m],y[m]);row[name+'_clean_accuracy']=pair_accuracy(base[m],y[m]);row[name+'_accuracy_delta']=row[name+'_accuracy']-row[name+'_clean_accuracy'];row[name+'_order_flip']=1-pair_accuracy(s[m],base[m])
   row['ooc_drop_5pp']=float(row['ooc_accuracy_delta']<-.05)
   i,j=np.triu_indices(int(oo.sum()),1);dy=y[oo][i]-y[oo][j];keep=abs(dy)>1e-6;before=(base[oo][i]-base[oo][j])*dy;after=(s[oo][i]-s[oo][j])*dy
   row['ooc_correct_to_wrong']=float(np.mean(((before>0)&(after<0))[keep]));row['ooc_wrong_to_correct']=float(np.mean(((before<0)&(after>0))[keep]))
   if 'ig_pair_ids' in z:
    a,c=z['ig_pair_ids'][0];direction=np.sign(z['ig_oracle_pair_margin'][0]);row['ig_pair_margin_delta']=float(((z[key][a]-z[key][c])-(z['clean'][a]-z['clean'][c]))*direction)
   records.append(row)
 logs=sorted({r['log'] for r in records});rng=np.random.default_rng(813);draws=rng.integers(len(logs),size=(4000,len(logs))) if logs else []
 def stats(rows,metric):
  rows=[r for r in rows if np.isfinite(r.get(metric,np.nan))]
  if not rows:return {'n':0,'mean':None,'ci95':None}
  vals={l:np.array([r[metric] for r in rows if r['log']==l]) for l in logs}
  sums=np.array([vals[l].sum() for l in logs]);counts=np.array([len(vals[l]) for l in logs]);den=counts[draws].sum(1);boot=sums[draws].sum(1)[den>0]/den[den>0]
  return {'n':len(rows),'mean':float(np.mean([r[metric] for r in rows])),'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'scene_quantiles_10_50_90':np.percentile([r[metric] for r in rows],[10,50,90]).tolist()}
 metrics=['ooc_drop_5pp','ooc_correct_to_wrong','ooc_wrong_to_correct','top1_harm_1pp','top1_gain_1pp','top1_equal_quality','top1_harm','top1_gain','top1_flip','regret_delta','clean_regret','edited_regret','ooc_accuracy','ooc_clean_accuracy','ooc_accuracy_delta','ooc_order_flip','valid_ooc_accuracy_delta','ig_pair_margin_delta']
 variants={k:{m:stats([r for r in records if r['variant']==k],m) for m in metrics} for k in sorted({r['variant'] for r in records})}
 comparisons={}
 lookup={(r['token'],r['variant']):r for r in records}
 for depth in [0,6,11]:
  for dose in [10,25,50]:
   for kind in ['low_ig','geometry_outside','high_ig','row_matched_low_ig']:
    key=f'drop_d{depth}_{kind}_{dose}';paired=[]
    for r in records:
     if r['variant']!=key:continue
     controls_=[lookup.get((r['token'],f'drop_d{depth}_random{seed}_{dose}')) for seed in [17,29,43]]
     if any(x is None for x in controls_):continue
     paired.append({'log':r['log'],**{m:r[m]-np.mean([c[m] for c in controls_]) for m in ['ooc_accuracy_delta','ooc_order_flip','regret_delta','top1_flip']}})
    comparisons[key+'_minus_random']={m:stats(paired,m) for m in ['ooc_accuracy_delta','ooc_order_flip','regret_delta','top1_flip']}
 dump(R/'metrics/noncritical_paired.json',dict(scope='39 old exploratory test scenes, 3 logs; log bootstrap 4000, few independent logs',scenes=len(controls),logs=logs,controls=controls,variants=variants,paired_vs_random=comparisons,per_scene=records))
 lines=['# Non-critical patch robustness: paired old-test analysis',f'Scenes: {len(controls)}; logs: {len(logs)}. All original trajectory candidates and labels fixed. OOC excludes both native candidate sets. Original model, no retraining.','Attribution measures one retrospectively selected wrong pair. Geometry outside excludes all candidate corridors and GT object boxes, with dilation. Neither is guaranteed semantic irrelevance.','Variant | N | OOC accuracy % | OOC accuracy change pp | OOC ordering changed % | top1 changed % | oracle regret change','---|---:|---:|---:|---:|---:|---:']
 for key,v in variants.items():
  if key.startswith('drop_d0_') or key.startswith('rgb_'):
   def vmean(m):return v[m]['mean'] if v[m]['mean'] is not None else float('nan')
   lines.append(f"{key} | {v['ooc_accuracy']['n']} | {100*vmean('ooc_accuracy'):.2f} | {100*vmean('ooc_accuracy_delta'):+.2f} | {100*vmean('ooc_order_flip'):.2f} | {100*vmean('top1_flip'):.2f} | {vmean('regret_delta'):+.4f}")
 lines+=['','Intervals and paired contrasts versus 3 random seeds are in metrics/noncritical_paired.json. Bootstrap samples entire logs; only 3 logs are available. Zero-token no-op and final patch structural controls are checked exactly.']
 (R/'NONCRITICAL_PAIRED.md').write_text('\n'.join(lines)+'\n')
 print('ANALYZED',len(controls),len(variants),flush=True)
if __name__=='__main__':
 lock=open(R/'noncritical_analysis.lock','w');fcntl.flock(lock,fcntl.LOCK_EX);main()
