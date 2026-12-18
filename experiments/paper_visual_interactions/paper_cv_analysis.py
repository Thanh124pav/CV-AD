"""Locked primary test, factorial ANOVA, coverage and downstream paper tables."""
from paper_cv_features import *
import itertools,hashlib,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def paired(rows,method,reference='original',fields=None):
 fields=fields or ['quality','native','ooc','regret','pdms','zero'];base={r['token']:r for r in rows if r['method']==reference};out={}
 for metric in fields:
  take=[(r['log'],r[metric]-base[r['token']][metric]) for r in rows if r['method']==method and r['token'] in base and np.isfinite(r[metric]) and np.isfinite(base[r['token']][metric])];logs=sorted({l for l,v in take})
  if not logs:continue
  sums=np.array([sum(v for l,v in take if l==log) for log in logs]);n=np.array([sum(l==log for l,v in take) for log in logs]);d=np.random.default_rng(314).integers(len(logs),size=(5000,len(logs)));b=sums[d].sum(1)/n[d].sum(1);out[metric]=dict(delta=float(np.mean([v for l,v in take])),ci95=np.percentile(b,[2.5,97.5]).tolist(),logs=len(logs),scenes=len(take))
 return out


def anova(grid):
 # Exact uniform functional ANOVA. Keep axes of integrated variables length1
 # so every subset component broadcasts back into the5-dimensional grid.
 components={};variance={}
 for order in range(6):
  for subset in itertools.combinations(range(5),order):
   axes=tuple(i for i in range(5) if i not in subset);v=grid.mean(axis=axes,keepdims=True) if axes else grid.copy()
   for old,component in components.items():
    if set(old).issubset(subset):v=v-component
   components[subset]=v;variance[subset]=np.mean(v*v,axis=(0,1,2,3,4)) if subset else np.zeros(grid.shape[-1])
 total=np.var(grid,axis=(0,1,2,3,4));recovery=sum(v for key,v in variance.items() if key);assert np.allclose(recovery,total,rtol=1e-8,atol=1e-10)
 byorder=np.array([sum(v for key,v in variance.items() if len(key)==order) for order in range(1,6)]);return byorder/np.maximum(total,1e-20),total


def analyze_primary(manifest):
 opening=json.loads((OUT/'TEST_OUTCOME_OPENING.json').read_text());assert opening['selection_sha256']==hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest();assert opening['precommit_sha256']==hashlib.sha256((OUT/'PRECOMMIT.json').read_bytes()).hexdigest();records=[]
 for e in manifest['scenes']:
  if e['split']!='test':continue
  path=OUT/'predictions/test'/f"{e['token']}.npz";assert opening['prediction_sha256'][path.name]==hashlib.sha256(path.read_bytes()).hexdigest();z=np.load(path);gt=np.load(OUT/'oracle/test'/f"{e['token']}.npz");b=np.load(OUT/'banks'/f"{e['token']}.npz");metrics=all_metrics(z['scores'],gt['oracle'],gt['components'],b['sources'])
  for j,method in enumerate(z['methods']):records.append(dict(token=e['token'],log=e['log'],location=e['map_location'],speed=e['speed'],actors=e['actor_count'],method=str(method),**{k:float(v[j]) for k,v in metrics.items()}))
 methods=sorted({r['method'] for r in records});contrasts={m:paired(records,m) for m in methods};primary=contrasts['adaptive'];q=primary.get('quality');reg=primary.get('regret');native=primary.get('native');zero=primary.get('zero');gate=all(v is not None for v in [q,reg,native,zero]) and q['delta']>=.005 and q['ci95'][0]>0 and reg['ci95'][1]<=.005 and native['ci95'][0]>=-.01 and zero['ci95'][1]<=.005;summary={m:{k:float(np.nanmean([r[k] for r in records if r['method']==m])) for k in ['quality','native','ooc','regret','pdms','zero']} for m in methods};groups={}
 for city in sorted({r['location'] for r in records}):groups[city]=paired([r for r in records if r['location']==city],'adaptive')
 for name,cond in [('stopped',lambda r:r['speed']<1),('moving',lambda r:r['speed']>=1),('crowded',lambda r:r['actors']>=20),('less_crowded',lambda r:r['actors']<20)]:groups[name]=paired([r for r in records if cond(r)],'adaptive')
 dump(OUT/'PRIMARY_RESULTS.json',dict(primary_method='adaptive',supported=bool(gate),primary=primary,summary=summary,contrasts=contrasts,exploratory_subgroups=groups,per_scene=records,scope='150scenes50officialnavtest logs. One preregistered primary comparison; other methods/subgroups exploratory, no re-selection. Quality validOOC pair accuracy. Native pool refers toDrivoR generator.'))
 return records,summary,contrasts,gate


def analyze_factorial(manifest):
 rows=[];ceilings=[];coverage=[]
 for e in manifest['scenes']:
  dest=OUT/'scenes'/e['token'];p=np.load(dest/'profiles.npz');sp=np.load(dest/'spatial56.npz');entry=dict(token=e['token'],log=e['log'],split=e['split'],location=e['map_location'],max56=float(sp['potential'].max()),mean56=float(sp['potential'].mean()),side56_count=len(sp['potential']))
  for side in [28,14]:
   path=dest/f'spatial{side}.npz'
   if path.exists():z=np.load(path);entry['max'+str(side)]=float(z['potential'].max());entry['side'+str(side)+'_count']=len(z['potential'])
  coverage.append(entry)
  if not e['dense5']:continue
  s=p['scores'];l=p['logits'];gt=np.load(OUT/'oracle'/e['split']/f"{e['token']}.npz");b=np.load(OUT/'banks'/f"{e['token']}.npz");metrics=all_metrics(s,gt['oracle'],gt['components'],b['sources']);base=s[0];winner=int(base.argmax());runner=int(p['diverse_ids'][1]);values=np.c_[s[:,winner]-s[:,runner],l[:,winner,:3],metrics['quality'],metrics['regret']];names=['score_margin','NOC_logit','DAC_logit','DDC_logit','validOOC_accuracy','regret'];profile_indices=np.rint((p['profiles']+1)*2).astype(int);flat=np.ravel_multi_index(profile_indices.T,(5,)*5);assert len(s)==3125 and len(np.unique(flat))==3125;ordered=np.empty_like(values);ordered[flat]=values
  # Scenes without eligible good-vs-better pairs leave that targetNaN.
  finite=np.isfinite(ordered).all(0);fractions,total=anova(ordered[:,finite].reshape((5,)*5+(-1,)))
  for col,name in enumerate(np.array(names)[finite]):
   for order in range(1,6):rows.append(dict(token=e['token'],log=e['log'],split=e['split'],variable=str(name),order=order,variance_fraction=float(fractions[order-1,col]),total_variance=float(total[col])))
  valid=(metrics['regret']<=metrics['regret'][0])&(metrics['native']>=metrics['native'][0]-.01)
  if np.isfinite(metrics['quality'][0]):ceilings.append(dict(token=e['token'],log=e['log'],split=e['split'],oracle_best_gain=float(np.nanmax(metrics['quality'])-metrics['quality'][0]),oracle_constrained_gain=float(np.nanmax(np.r_[metrics['quality'][0],metrics['quality'][valid]])-metrics['quality'][0])))
  print('PAPER_ANOVA',e['split'],e['token'],flush=True)
 dump(OUT/'FACTORIAL_RESULTS.json',dict(variance_components=rows,oracle_assisted_upper_bounds=ceilings,position_coverage=coverage,scope='Exact uniform5^5 functional ANOVA on48 frozen dense scenes. Oracle best profiles use outcomes and are only optimistic descriptive upper bounds; never the learned method. Spatial28/14 probe suppression,56probes bothblur/sharpen, do not compare maxima as same intervention distribution.'))
 for name,data in [('anova',rows),('oracle_ceiling',ceilings)]:
  with (OUT/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 return rows


def analyze_secondary(manifest):
 cem=[];transfer=[]
 for e in manifest['scenes']:
  if e['split']!='test' or not e['dense5']:continue
  z=np.load(OUT/'cem'/f"{e['token']}_oracle.npz");names=list(z['names'])
  for method in ['original','adaptive','random_profile']:
   indices=[names.index(method+f'_seed{seed}') for seed in [2,3,5]];cem.append(dict(token=e['token'],log=e['log'],method=method,pdms=float(z['oracle'][indices].mean()),zero=float((np.prod(z['components'][indices,:4],axis=1)==0).mean())))
  p=np.load(OUT/'gtrs'/f"{e['token']}.npz");gt=np.load(OUT/'oracle/test'/f"{e['token']}.npz");b=np.load(OUT/'banks'/f"{e['token']}.npz");metrics=all_metrics(p['scores'],gt['oracle'],gt['components'],b['sources'])
  for i,m in enumerate(p['methods']):transfer.append(dict(token=e['token'],log=e['log'],method=str(m),**{k:float(v[i]) for k,v in metrics.items()}))
 result=dict(cem_comparison={m:paired(cem,m,fields=['pdms','zero']) for m in ['adaptive','random_profile']},gtrs_comparison=paired(transfer,'transferred_adaptive'),cem_per_scene=cem,gtrs_per_scene=transfer,scope='CEM:3seeds averaged within scene then log-bootstrap24logs. GTRS:physical image profile transfer on fixed DrivoR-origin candidate pool; no own-vocabulary OOC claim. CEMeditedscore scale native64positive-affine calibrated without oracle.')
 dump(OUT/'SECONDARY_RESULTS.json',result);return result


def main():
 manifest=json.loads((OUT/'data/manifest.json').read_text());assert len(manifest['logs'])==100 and len(manifest['scenes'])==300;assert len(set(manifest['logs']).intersection(manifest['excluded_prior_logs']))==0;selection=json.loads((OUT/'selection.json').read_text());testlogs={l for l,s in manifest['logs'].items() if s=='test'};assert not testlogs.intersection(selection['train_logs']+selection['validation_logs']);assert len(testlogs)==50
 records,summary,contrasts,supported=analyze_primary(manifest);orders=analyze_factorial(manifest);secondary=analyze_secondary(manifest);from paper_cv_mechanisms import analyze as analyze_mechanisms
 mechanisms=analyze_mechanisms(manifest);figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
 methods=['fixed','adaptive','random_profile','mean_ensemble','random_mask_ensemble'];fig,axes=plt.subplots(1,2,figsize=(13,4))
 for ax,metric,title in [(axes[0],'quality','ValidOOC accuracy delta (pp)'),(axes[1],'regret','Regret delta (PDMS points)')]:
  means=[100*contrasts[m].get(metric,dict(delta=float('nan')))['delta'] for m in methods];low=[100*contrasts[m].get(metric,dict(ci95=[float('nan')]*2))['ci95'][0] for m in methods];hi=[100*contrasts[m].get(metric,dict(ci95=[float('nan')]*2))['ci95'][1] for m in methods];ax.errorbar(range(5),means,yerr=[np.maximum(np.array(means)-low,0),np.maximum(np.array(hi)-means,0)],fmt='o',capsize=4);ax.axhline(0,color='gray',ls='--');ax.set(xticks=range(5),xticklabels=methods,title=title);ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.2)
 fig.suptitle('150 scenes /50 official NAVSIM test logs; locked primary adaptive');fig.tight_layout();fig.savefig(figdir/'primary.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4));variables=['score_margin','NOC_logit','DAC_logit','DDC_logit'];bottom=np.zeros(4)
 for order in range(1,6):
  values=[np.mean([r['variance_fraction'] for r in orders if r['split']=='test' and r['variable']==v and r['order']==order]) for v in variables];ax.bar(variables,values,bottom=bottom,label=f'order{order}');bottom+=values
 ax.set(ylabel='Fraction of uniform-profile variance',title='Exact5-level factorial ANOVA:24 preselected test scenes');ax.legend();fig.tight_layout();fig.savefig(figdir/'interaction_orders.png',dpi=180);plt.close(fig)
 with (OUT/'primary_per_scene.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 lines=['# Expanded visual-feature interaction study','', f'Complete:300 fresh scenes/100logs;90train/60validation/150officialtest scenes. Primary gain supported={supported}.', '', 'This document reports all planned methods, including null/negative results. Original26-scene pilots are excluded from the new study. Source checkpoint training provenance still requires verification before claiming source-model training disjointness.', '', '## Locked primary test', '', 'Method | quality % | regret ×100 | zero %','---|---:|---:|---:']
 for m,v in summary.items():lines.append(f'{m} | {100*v["quality"]:.3f} | {100*v["regret"]:.3f} | {100*v["zero"]:.2f}')
 lines += ['', '![Primary results](../runs/cv_deep_20261209/paper_visual_interactions_20261211/figures/primary.png)', '', 'Gain gate is intersection of practical quality delta>=0.5pp, positive95%CI, regret/native/zero noninferiority bounds. Exact contrasts in PRIMARY_RESULTS.json. A gain in one secondary method does not replace the adaptive primary.', '', '## Interaction order and positional coverage', '', '![Exact functional ANOVA](../runs/cv_deep_20261209/paper_visual_interactions_20261211/figures/interaction_orders.png)', '', 'Each scene has1008global56pxwindows atblur/sharpen±0.5.48frozen scenes additionally full28pxgrid and3125joint5-level profiles;6havefull14pxgrid. 355common profiles coverall243ternary configurations plus125orthogonal5-level rows ofstrength3. FunctionalANOVA is uniform over the artificial intervention grid; not a natural-image distribution or semantic causal claim.', '', 'FACTORIAL_RESULTS.json andanova.csv showvariancebyinteractionorder,oracle-assistedoptimisticceilings,andcoveragecounts. Full3125results were not used to pick a test-time configuration from test labels.', '', '## Visual mechanisms and controls', '', 'VISUAL_MECHANISMS.json retains isolated top5 effect correlations, conditional blur-to-sharp sign reversals across625contexts/feature, full-grid concentration and spatial coordinates. cv_structure_controls.csv reports equal-pixel/equal-RMS Sobel high/low/random controls plus mean-preserving and bilateral blur. These quantify how ranking responds; they do not establish improved accuracy or semantic causality.', '', '## Downstream and cross-scorer',json.dumps(secondary['cem_comparison'],indent=2),json.dumps(secondary['gtrs_comparison'],indent=2), '', 'CEMuses3pairedseeds on24fixedtestscenes andper-native score-scale matching to controlcomfortpenalty. Rawofficialsingle-stagePDMS,notEPDMSorclosed-loop. GTRStransferssameimageintervention oncommonDrivoR-originbank; doesnotestablishallscorersorown-nativeOOCgeneralization.', '', '## Reproducibility and limits', '', 'PRECOMMIT.json,manifest/model/code hashes andTEST_OUTCOME_OPENING.json document separation. Exact sample/missingstrata andcitysubgroups included; subgroups andoracleceilingsareexploratory. Fullscores,logits,profileindices andGT are retained. Adaptiveinference includesfull localizationand355queries; reportcompute instead ofclaimingrealtime. No omittedfailedscene orpost-test re-selection.']
 (P/'reports/paper_visual_interactions/visual_interactions_paper_results.md').write_text('\n'.join(lines)+'\n');dump(OUT/'STUDY_DONE.json',dict(scenes=300,logs=100,primary_supported=bool(supported),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));print('PAPER_STUDY_DONE',supported,flush=True)

if __name__=='__main__':main()
