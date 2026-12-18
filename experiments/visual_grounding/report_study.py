import json,re,datetime,collections,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from evaluate_study import bootstrap,collapsed,group_method
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2';OLD=P/'runs/toad_visual_grounding_20261209_0143'
plt.rcParams.update({'figure.dpi':140,'savefig.dpi':180,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def load(name):return json.loads((R/name).read_text())
def stat_text(stat,scale=100):
 if not stat or stat['mean'] is None:return 'undefined'
 return f"{stat['mean']*scale:.2f} [{stat['lo']*scale:.2f}, {stat['hi']*scale:.2f}]"
def save(fig,name):fig.tight_layout();fig.savefig(R/'figures'/name,bbox_inches='tight');plt.close(fig)
def grouped(rows,model,method,split='test',metric='new_acc'):
 rs=[r for r in rows if r['model']==model and group_method(r['method'])==method and r['split']==split];groups={}
 for row in rs:groups.setdefault(row['token'],[]).append(row[metric])
 return [float(np.nanmean(v)) for v in groups.values()]
def verdict(delta):
 if not delta:return 'Blocked / untested'
 s=delta['new_acc']['scene'];n=delta['native_acc']['scene'];reg=delta['regret']['scene']
 if s['mean'] is None:return 'Inconclusive: no eligible oracle pairs'
 if n['hi'] is not None and n['hi']<-.01:return 'Joint contract not met: native-ranking loss exceeds the allowed 1 pp'
 if reg['lo'] is not None and reg['lo']>0:return 'Joint contract not met: top-1 regret worsens'
 point=s['mean']>=.02 and n['mean'] is not None and n['mean']>=-.01 and reg['mean']<0
 if point and s['lo']>0 and reg['hi']<0:return 'Preliminary positive method signal; mechanism needs separate evidence'
 if point:return 'Inconclusive positive direction; uncertainty remains'
 if s['hi']<.02:return 'Tested method failed the +2 pp practical ranking-gain contract'
 return 'Inconclusive: practical improvement neither established nor ruled out'

def figures(rows,summary,deltas):
 # Visual intervention effects: paired scene differences relative to the original scorer.
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 edits=['critical_blur','shifted_blur','random_blur','critical_sharpen','shifted_sharpen','random_sharpen']
 for ax,model in zip(axes,['drivor','gtrs']):
  base=collapsed(rows,model,'original','test')
  for i,method in enumerate(edits):
   other=collapsed(rows,model,method,'test');tokens=sorted(set(base)&set(other));st=bootstrap([other[t]['new_acc']-base[t]['new_acc'] for t in tokens])
   if st['mean'] is not None:ax.errorbar(st['mean']*100,i,xerr=[[100*(st['mean']-st['lo'])],[100*(st['hi']-st['mean'])]],fmt='o',color='#20639b' if 'blur' in method else '#d17a22',capsize=3)
  ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(len(edits)),[s.replace('_',' ') for s in edits]);ax.set_xlabel('Change in OOC pair accuracy (percentage points)');ax.set_title(model+' — held-out development logs')
 save(fig,'visual_interventions.png')
 # Matched head depth curves.
 fig,axes=plt.subplots(1,3,figsize=(15,4))
 setups=[('drivor',[3,6,9,12],'d{}_local_{}','Backbone depth (DrivoR)'),('gtrs',[1,2,3],'gtrs_d{}_{}','Scorer decoder depth (GTRS)'),('drivor',[1,2,3,4],'drivor_decoder_d{}_{}','Scorer decoder depth (DrivoR)')]
 for ax,(model,depths,template,title) in zip(axes,setups):
  for setting,color in [('expanded','#20639b'),('native','#df8f2d')]:
   xs=[];means=[];los=[];his=[]
   for depth in depths:
    key=f'{model}/{template.format(depth,setting)}/test'
    if key not in summary:continue
    st=summary[key]['new_acc']
    if st['mean'] is None:continue
    xs.append(depth);means.append(st['mean']*100);los.append((st['mean']-st['lo'])*100);his.append((st['hi']-st['mean'])*100)
   if xs:ax.errorbar(xs,means,yerr=[los,his],marker='o',capsize=3,label=setting,color=color)
  ax.set_title(title);ax.set_xlabel('Frozen prefix layers');ax.set_ylabel('OOC pair accuracy (%)');ax.legend();ax.set_xticks(depths)
 fig.suptitle('Matched heads; three training seeds averaged per scene; 95% scene bootstrap CI',y=1.02)
 save(fig,'layerwise_ranking.png')
 # Exact common OOC pairs, no model-native proposals included.
 fig,axes=plt.subplots(1,2,figsize=(9,4))
 for ax,metric,label in zip(axes,['new_acc','regret'],['Pair accuracy (%)','Top-1 oracle regret (PDMS points)']):
  for i,model in enumerate(['drivor_shared_ooc','gtrs_shared_ooc']):
   st=summary[f'{model}/original/test'][metric]
   if st['mean'] is not None:ax.bar(i,st['mean']*100,color=['#20639b','#d17a22'][i]);ax.errorbar(i,st['mean']*100,yerr=[[100*(st['mean']-st['lo'])],[100*(st['hi']-st['mean'])]],fmt='none',color='black',capsize=3)
  ax.set_xticks([0,1],['DrivoR','GTRS-Aug']);ax.set_ylabel(label)
 fig.suptitle('Same 73 independent/CEM candidates per scene; cross-model exploratory control',y=1.02);save(fig,'fixed_dynamic_common_pairs.png')
 # Distance bins: per-scene eligible pair aggregation, keep model-specific native distance.
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 bins=['distance_0_0.25_acc','distance_0.25_1_acc','distance_1_2_acc','distance_2_5_acc','distance_5_inf_acc']
 for ax,model in zip(axes,['drivor','gtrs']):
  methods=['original','critical_sharpen','selected_expanded' if model=='drivor' else 'gtrs_selected_expanded']
  for method in methods:
   vals=[];low=[];high=[];positions=[]
   for i,metric in enumerate(bins):
    samples=grouped(rows,model,method,metric=metric);st=bootstrap(samples)
    if st['mean'] is not None:positions.append(i);vals.append(st['mean']*100);low.append((st['mean']-st['lo'])*100);high.append((st['hi']-st['mean'])*100)
   if positions:ax.errorbar(positions,vals,yerr=[low,high],marker='o',capsize=2,label=method)
  ax.set_xticks(range(5),['0–.25','.25–1','1–2','2–5','>5']);ax.set_xlabel('Mean XY distance to native set (m)');ax.set_ylabel('OOC within-bin pair accuracy (%)');ax.set_title(model);ax.legend(fontsize=8)
 save(fig,'ranking_vs_native_distance.png')
 # Appearance/semantic accessibility from the same frozen patch readout.
 probe=json.loads((OLD/'metrics/probes.json').read_text())['per_scene'];fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,metric,label in zip(axes,['rgb_mse','occupancy_ap'],['RGB reconstruction MSE (normalized RGB)','Current object-center occupancy AP']):
  for split,color in [('val','#df8f2d'),('test','#20639b')]:
   xs=[];ys=[];lo=[];hi=[]
   for depth in [3,6,9,12]:
    v=[e[metric] for e in probe if e['depth']==depth and e['split']==split and metric in e];st=bootstrap(v)
    if st['mean'] is not None:xs.append(depth);ys.append(st['mean']);lo.append(st['mean']-st['lo']);hi.append(st['hi']-st['mean'])
   ax.errorbar(xs,ys,yerr=[lo,hi],marker='o',capsize=3,label=split,color=color)
  ax.set_xlabel('DrivoR frozen backbone layer');ax.set_ylabel(label);ax.legend()
 save(fig,'linear_feature_probes.png')
 # Matched region/shortcut readouts and the context hypothesis.
 methods=['original','d12_global_expanded','d12_local_expanded','d12_random_expanded','d12_zero_expanded','d12_multiscale_expanded','native_reference','independent_reference','single_query']
 fig,axes=plt.subplots(1,2,figsize=(14,5))
 for ax,metric,label in zip(axes,['new_acc','regret'],['OOC pair accuracy (%)','Top-1 oracle regret (PDMS points)']):
  labels=[];points=[];los=[];his=[]
  for method in methods:
   key=f'drivor/{method}/test'
   if key not in summary:continue
   st=summary[key][metric]
   if st['mean'] is None:continue
   labels.append(method);points.append(st['mean']*100);los.append((st['mean']-st['lo'])*100);his.append((st['hi']-st['mean'])*100)
  ax.errorbar(points,range(len(points)),xerr=[los,his],fmt='o',capsize=3);ax.set_yticks(range(len(labels)),labels);ax.set_xlabel(label)
 save(fig,'controlled_fallbacks.png')
 # Grounded visual-mask QA: source images and inference-only projected corridor masks.
 e=json.loads((P/'data/manifest.json').read_text())['scenes'][0];v=np.load(R/'metrics'/f"{e['token']}_visual.npz");fig,axes=plt.subplots(2,4,figsize=(14,5))
 for c,name in enumerate(['CAM_F0','CAM_B0','CAM_L0','CAM_R0']):
  image=np.array(Image.open(P/'data/sensor_blobs'/e['images'][name]).resize((574,336)))
  for row,key in enumerate(['critical_mask','shifted_mask']):
   axes[row,c].imshow(image);mask=np.asarray(Image.fromarray(v[key][c]).resize((574,336),Image.Resampling.NEAREST));axes[row,c].imshow(np.ma.masked_where(mask==0,mask),cmap='autumn',alpha=.35,vmin=0,vmax=1);axes[row,c].axis('off');axes[row,c].set_title(name+' / '+key.replace('_mask',''))
 save(fig,'mask_projection_examples.png')

def downstream():
 rows=json.loads((P/'data/manifest.json').read_text())['scenes'];out=[]
 for e in rows:
  token=e['token'];o=np.load(R/'metrics'/f'{token}_oracle.npz');out.append(dict(**e,model='DrivoR',method='native',score=float(o['native_selected_oracle'])));out.append(dict(**e,model='DrivoR',method='original TOAD',score=float(o['original_toad_oracle'])))
  for path in (R/'downstream').glob(f'{token}_*_oracle.npz'):
   name=path.name.removeprefix(token+'_').removesuffix('_oracle.npz');a=np.load(path)['oracle']
   if name=='gtrs_original':out.append(dict(**e,model='GTRS-Aug',method='native',score=float(a[0])));out.append(dict(**e,model='GTRS-Aug',method='portable CEM',score=float(a[1])))
   else:out.append(dict(**e,model='DrivoR' if name.startswith('drivor') else 'GTRS-Aug',method=name,score=float(a[1])))
 stats={}
 for model,method in sorted({(e['model'],e['method']) for e in out}):
  for split in ['val','test']:
   es=[e for e in out if e['model']==model and e['method']==method and e['split']==split]
   if es:stats[f'{model}/{method}/{split}']=bootstrap([e['score'] for e in es])
 (R/'metrics/downstream_per_scene.json').write_text(json.dumps(out,indent=2));(R/'metrics/downstream_summary.json').write_text(json.dumps(stats,indent=2))
 fig,ax=plt.subplots(figsize=(10,4));items=[(k,v) for k,v in stats.items() if k.endswith('/test')]
 for i,(key,s) in enumerate(items):ax.bar(i,100*s['mean'],color='#20639b' if key.startswith('DrivoR') else '#d17a22');ax.errorbar(i,100*s['mean'],yerr=[[100*(s['mean']-s['lo'])],[100*(s['hi']-s['mean'])]],fmt='none',color='black',capsize=3)
 ax.set_xticks(range(len(items)),[k.removesuffix('/test').replace('/','\n') for k,v in items],rotation=15,ha='right');ax.set_ylabel('Official v2 raw single-stage PDMS ×100');ax.set_title('Held-out development scenes; not full two-stage EPDMS');save(fig,'downstream_cem.png')
 return stats

def report(rows,summary,deltas,down):
 manifest=load('configs/splits.json');scenes=manifest['scenes'];counts=collections.Counter(e['split'] for e in scenes);logs=collections.Counter(manifest['logs'].values());source_counts=collections.Counter();eligible={};zero={}
 for e in scenes:
  b=np.load(R/'candidate_bank'/f"{e['token']}.npz");o=np.load(R/'metrics'/f"{e['token']}_oracle.npz");valid=np.isfinite(o['oracle']);source_counts.update(b['sources'][valid]);zero[e['token']]=np.unique(o['oracle'][valid]).size==1
 for model in ['drivor','gtrs']:
  rs=[e for e in rows if e['model']==model and e['method']=='original' and e['split']=='test'];eligible[model]={k:int(sum(e[k] for e in rs)) for k in ['native_pairs','new_pairs','mixed_pairs']};eligible[model]['eligible_ooc_scenes']=sum(np.isfinite(e['new_acc']) for e in rs);eligible[model]['eligible_native_scenes']=sum(np.isfinite(e['native_acc']) for e in rs)
 key1='drivor/d12_local_expanded-d12_global_expanded/test';key2='drivor/selected_expanded-d12_local_expanded/test';keyg='gtrs/gtrs_selected_expanded-gtrs_d3_expanded/test';keyd='drivor/drivor_decoder_selected_expanded-drivor_decoder_d4_expanded/test'
 lines=['# TOAD visual grounding — executed preliminary study','',f'Completed UTC: {datetime.datetime.now(datetime.timezone.utc).isoformat()}','', '## Executive decision','',f'- Proposal 1, trained corridor readout vs matched global control: **{verdict(deltas.get(key1))}**.',f'- Proposal 2, DrivoR backbone truncation vs matched final-depth head: **{verdict(deltas.get(key2))}**.',f'- Proposal 2, GTRS decoder truncation: **{verdict(deltas.get(keyg))}**.',f'- Aligned functional-stage DrivoR decoder control: **{verdict(deltas.get(keyd))}**.','', 'These are actual real-scene runs. A mechanism is not established by a trained-head gain, RGB reconstruction, or mask sensitivity alone. The study is a log-disjoint development experiment; it is not a full NAVHARD benchmark and reports no EPDMS.','', '## Coverage and integrity','',f'- Scenes: {dict(counts)}; logs: {dict(logs)}. Official navtrain metadata, OpenScene revision a76f840b65e972bc45e56c2adced897498e9a026. Train/validation/test assignments were frozen before supervision.',f'- Shared full bank: 577 deduplicated 4-second trajectories per scene; 201 labelled IDs per scene, {sum(source_counts.values()):,} total final labels. Labelled source totals: {dict(source_counts)}. All native sets, independent perturbations and all five CEM generations remain represented.', '- The common 73-candidate OOC subset excludes both models’ native subsets; all fixed/dynamic comparisons on this subset use identical candidate pairs and oracle targets. GTRS own-native diagnostic subset is top64 from its 8192-entry vocabulary, not its full vocabulary.', '- All fitted heads/refiners/probes use permitted navtrain development logs. These test logs are held out for newly fitted heads, **not guaranteed unseen during pretrained planner training**. No warmup/navhard/navtest oracle labels were used for fitting or selection.', '- Canonical metric: upstream NAVSIM-v2 **raw single-stage PDMS**, human_penalty_filter=False, log-replay traffic, two-frame extended comfort excluded. Oracle progress is normalized against the fixed PDM reference per candidate. Full two-stage synthetic continuations are unavailable, so this is **not EPDMS**.', '- Every scene’s batched oracle was checked against three official per-candidate calls. Original v1 NumPy 1.23.5 labels were invalid due to a failed pseudoinverse sanity check and were quarantined; final labels use NumPy 1.26.4 and upstream float64 LQR. TOAD-fork float32 inverse labels are separately archived and never mixed with canonical head supervision.', f'- Test eligible pair totals: {eligible}. Constant-oracle test scenes: {sum(zero[e["token"]] for e in scenes if e["split"]=="test")}/{counts["test"]}; ties remain in the data and are excluded only when no oracle ordering exists.','', '## Baseline reproduction and interfaces','', '| Model | Actual coverage | Interface and interpretation |','|---|---|---|','| DrivoR v2 published TOAD checkpoint | Strict tensor load, portable synthetic CEM smoke, 157 real scenes, native/perturbed/CEM ranking, visual edits, backbone and scorer-depth heads, original TOAD | Arbitrary 8-pose trajectories; same original generator, fixed checkpoint/backbone |','| GTRS-Aug teacher | Strict full checkpoint load, 157 real scenes, common-bank OOC scoring and visual edits, decoder-prefix heads, portable CEM | Original combined-inference path with 8192-vocabulary context. Exact equivalence to TOAD Table V checkpoint remains unverified |','| SparseDriveV2 v2 90p3 | Strict checkpoint load, official CUDA ops built, 157 real native forwards and canonical native-oracle evaluation | Original scorer depends on selected path/velocity latent embeddings. No verified arbitrary-trajectory adapter; OOC comparison remains **blocked**, not failed |','', 'The native generator and portable CEM implementation were not trained or modified. CEM uses 5 generations, 64 samples and 8 elites with matched seeds/initial anchors within each model; DrivoR uses its native 8×0.5s interface, GTRS its native 40×0.1s interface. CEM banks were originally driven by DrivoR; this adaptive sampling source is a comparative selection bias, so independent perturbations are retained and reported separately.','', '## Held-out ranking results','', 'Values are mean [95% scene-bootstrap CI]. Accuracy is in percent; regret in PDMS points. Three head-training seeds are averaged within each scene. Paired log-bootstrap intervals are also saved; only three test logs limit generalization.','', '| Model / method | OOC pair accuracy | Native pair accuracy | Top-1 oracle regret |','|---|---:|---:|---:|']
 methods=[('drivor','original'),('drivor','critical_sharpen'),('drivor','d12_global_expanded'),('drivor','d12_random_expanded'),('drivor','d12_local_expanded'),('drivor','selected_expanded'),('drivor','drivor_decoder_d4_expanded'),('drivor','drivor_decoder_selected_expanded'),('gtrs','original'),('gtrs','critical_sharpen'),('gtrs','gtrs_d3_expanded'),('gtrs','gtrs_selected_expanded')]
 for model,method in methods:
  item=summary.get(f'{model}/{method}/test')
  if item:lines.append(f"| {model} / {method} | {stat_text(item['new_acc'])} | {stat_text(item['native_acc'])} | {stat_text(item['regret'])} |")
 lines+=['','### Primary paired comparisons','', '| Comparison | OOC Δ pp, scene CI | OOC Δ pp, log CI | Native Δ pp | Regret Δ points |','|---|---:|---:|---:|---:|']
 for key,label in [(key1,'P1 corridor − global'),('drivor/d12_local_expanded-d12_random_expanded/test','P1 corridor − area/row-matched random'),(key2,'P2 selected backbone − full'),(keyg,'P2 GTRS selected decoder − full'),(keyd,'P2 DrivoR selected decoder − full')]:
  d=deltas.get(key)
  if d:lines.append(f"| {label} | {stat_text(d['new_acc']['scene'])} | {stat_text(d['new_acc']['log'])} | {stat_text(d['native_acc']['scene'])} | {stat_text(d['regret']['scene'])} |")
 lines+=['','Minimum relevant effect was +2 pp OOC accuracy, no more than 1 pp native loss, and reduced regret. Non-significance is not falsification. A failure statement here applies to the tested method/data, not every possible visual intervention or truncation.','', '## Mechanism predictions','', '| Prediction | What was actually tested | Interpretation / limitation |','|---|---|---|','| P1 H1 decision-critical underrepresentation | Inference-only trajectory-corridor masks, row/area-matched controls; linear RGB and current object-center probes | Corridor is a geometric relevance proxy, not verified pair-specific causal evidence. Blur sensitivity measures functional use; RGB accessibility cannot establish loss of driving semantics |','| P1 H2 ranking generalization linked to evidence | Same candidate IDs/clean labels under visual edits, distance bins and per-scene errors | These are ablations/correlations, not valid scene-changing counterfactual labels. Novelty is measured, never inferred solely from OOC membership |','| P1 H3 intervention | Critical sharpening vs shifted/random/uniform sharpening; trained corridor vs matched random/global readouts | Additional head supervision is explicitly controlled. Empirical gains cannot be assigned to representation formation because backbone stayed frozen |','| P1 H4 fixed vs dynamic explanation | GTRS and DrivoR on common pairs and physical edits | Cross-model exploratory evidence only; architectures, camera crops, training data/objectives and score context differ. No controlled training-regime causality |','| P2 H1 information accessibility over depth | Same linear ridge probes at DrivoR blocks 3/6/9/12, ridge chosen on validation | Probe recoverability is capacity/target dependent and is not mutual information. No monotonic information-loss premise |','| P2 H2 specialization and H3 truncation | Matched full/intermediate heads, native-only and expanded supervision; selected depth fixed on validation | Full-depth controls receive exactly the same extra supervision. Test gains/CI are in the paired table above |','| P2 H4 larger late-layer degradation for fixed-vocabulary scorer | Matching scorer-decoder functional stages: GTRS 1/3,2/3,3/3 and DrivoR 1/4,2/4,3/4,4/4, identical TokenHead | Better aligned than backbone-vs-decoder comparison, still an uncontrolled cross-architecture test; precise interaction estimates are exploratory |','', '## Controlled fallback tests actually run','', '| Test | Controlled experiment | Status |','|---|---|---|','| F1 score composition | Same trained head: scalar output vs official PDMS recomposition of its component predictions; no additional supervision | Raw outputs, validation selection evidence and paired held-out deltas saved |','| F2 trajectory/ego shortcut | Matched-capacity zero-image head; same trained visual head under route/ego-matched different-log visual shuffling | Tests utilization of current-scene correspondence, not whether the encoder contains information |','| F3 complementary depths | Fixed 0.5 early+late pooled readout with same head/supervision/budget | Exploratory development hypothesis, then evaluated on held-out logs |','| F4 candidate-set interference | Frozen original scorer with fixed native64 references, independent64 matched references, and single-query ablation | Same trajectories/images/ego and labels. No optimizer or generator change. Diagnostic-bank context differs from ordinary 64-sample CEM, so downstream confirmation is required |','', 'No result was forced positive. Fallback hypotheses were recorded from source/development failures before their held-out measurements. See hypothesis_log.md for errors and rejected explanations.','', '## Downstream CEM','', '| Method / test | Raw single-stage PDMS ×100 [scene CI] |','|---|---:|']
 for key,st in down.items():
  if key.endswith('/test'):lines.append(f'| {key.removesuffix("/test")} | {stat_text(st)} |')
 gates=load('configs/integration_gates.json');passed=[k for k,v in gates.items() if v['pass_validation']]
 lines+=['',f'Validation-passed online intervention gates: {passed if passed else "none"}. A proposal intervention that failed the predeclared validation gate was not promoted to a downstream success claim. Original DrivoR TOAD and the GTRS portable control were actually run; GTRS portable CEM is not a verified Table V reproduction.','', '## Artifacts and reproducibility','', '- protocol.md: immutable splits, thresholds, target/evaluator and throughput addenda recorded before held-out ranking inspection.','- environment.txt, commands.log, configs/: exact repository revisions, checkpoint hashes, dependencies, seeds, selected epochs/depths and actual commands.','- candidate_bank/: full shared trajectories, stable IDs, origins/generations, native distances, relaxed feasibility flags, frozen features. Unlabelled candidates are explicitly NaN in oracle files.','- metrics/, cross_bank/, predictions/: oracle components, raw model components/scores, region/context edits, per-scene metrics and 2000-replicate paired scene/log CIs.','- checkpoints/: matched frozen-feature heads and their validation-selected configs.','- downstream/: actual CEM selected trajectories, generation traces and independently evaluated oracle outputs.','- figures/: masks, distance bins, visual intervention effects, depth curves, probes, fixed/dynamic common-pair controls, fallbacks and downstream CEM.','', 'Reproduce the final cycle from the project root with `source scripts/env.sh`, then `"$PY" experiments/core/oracle_navsim_official_raw_pdms.py`, the v2 launcher scripts, `"$PY" experiments/visual_grounding/evaluate_study.py`, and `"$PY" experiments/visual_grounding/report_study.py`. Full commands and error logs are retained. Dataset/checkpoint downloads are in the fetch scripts and runbook.','', '## Remaining limitations and next decision','', 'Primary limitations: 39 held-out development scenes from only 3 logs; pretrained-training overlap is possible; top64 GTRS native subset; DrivoR-driven adaptive candidates; raw unfiltered local v2 target instead of full two-stage EPDMS; SparseDrive arbitrary-scoring interface blocked; no backbone retraining or controlled fixed/dynamic training-regime experiment. These limit causal and benchmark claims.','', 'The next experiment should be chosen from the strongest **paired held-out and downstream-confirmed** signal, with a fresh log-disjoint confirmation set and the full compatible metric. If no signal clears that standard, prioritize a larger independent confirmation or a better controlled scorer/interface study rather than proposing an unvalidated visual module.','', '![Visual interventions](figures/visual_interventions.png)','![Matched depth curves](figures/layerwise_ranking.png)','![Common OOC pairs](figures/fixed_dynamic_common_pairs.png)','![Downstream CEM](figures/downstream_cem.png)']
 (R/'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
 (P/'README.md').write_text('# CV-AD — TOAD preliminary study\n\nCanonical v2 results: [FINAL_REPORT](runs/toad_visual_grounding_20261209_0143_v2/FINAL_REPORT.md).\n\nExecution scripts are in `experiments/`; original checkpoints/repositories and both exploratory and canonical runs are preserved.\n')
 print('REPORT WRITTEN',R/'FINAL_REPORT.md',flush=True)
if __name__=='__main__':
 rows=load('metrics/per_scene.json');summary=load('metrics/summary.json');deltas=load('metrics/paired_deltas.json');figures(rows,summary,deltas);down=downstream();report(rows,summary,deltas,down)
