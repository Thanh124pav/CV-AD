from pathlib import Path
import sys,json,collections,time
sys.path.insert(0,'/mnt/data/thanhpv/CV-AD/experiments/cv_deep')
import paper_cv_mechanisms as mech
from paper_cv_analysis import anova
from paper_cv_features import all_metrics
import numpy as np
O=Path('/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209/paper_visual_interactions_20261211');m=json.loads((O/'data/manifest.json').read_text());rows=[e for e in m['scenes'] if e['split']!='test' and (O/'scenes'/e['token']/'DONE.json').exists()];out=O/'interim_development_20261211';out.mkdir(exist_ok=True)
for sub in ['scenes','cv_controls']:
 target=out/sub
 if not target.exists() and not target.is_symlink():target.symlink_to(O/sub,target_is_directory=True)
mech.OUT=out;r=mech.analyze(dict(scenes=rows));print('MECHANISMS_FINISHED',len(rows),flush=True)
cor=np.array([x['cosine'] for x in r['isolated_feature_correlations'] if x['cosine'] is not None]);dims=r['effective_dimensions'];concentration=[x['energy80_window_fraction'] for x in r['spatial'] if x['feature']==0];camera=dict(collections.Counter(x['camera'] for x in r['spatial']));dose=r['multiscale_dose'];dosemeans={str(side):float(np.mean([x['response'] for x in dose if x['side']==side and x['visibility']==-1])) for side in [14,28,56]}
# Compare complete profile sweeps on critical vs random matched regions.
responses=[];topchanges=[];oracle=[];orders=[]
for e in rows:
 folder=O/'scenes'/e['token'];p=np.load(folder/'profiles.npz');random=np.load(folder/'random_profiles.npz');ids=p['diverse_ids'];base=p['scores'][0];scale=max(float(base[ids].std()),1e-3);n=int(p['common_count']);one={}
 for name,s in [('critical',p['scores'][:n]),('random',random['scores'])]:
  d=s[:,ids]-base[ids];resp=np.sqrt(np.mean((d-d.mean(1,keepdims=True))**2,axis=1))/scale;one[name]=float(resp[1:].mean());topchanges.append(dict(token=e['token'],log=e['log'],kind=name,change_fraction=float(np.mean(s[1:].argmax(1)!=base.argmax()))))
 responses.append(dict(token=e['token'],log=e['log'],**one))
 gtpath=O/'oracle'/e['split']/f"{e['token']}.npz"
 if gtpath.exists():
  gt=np.load(gtpath);b=np.load(O/'banks'/f"{e['token']}.npz");metrics=all_metrics(p['scores'][:n],gt['oracle'],gt['components'],b['sources']);q=metrics['quality'];qualityeligible=bool(np.isfinite(q[0]));delta=q-q[0];oracle.append(dict(token=e['token'],log=e['log'],split=e['split'],eligible=qualityeligible,baseline_quality=float(q[0]),baseline_regret=float(metrics['regret'][0]),oracle_best_gain=float(np.nanmax(delta)) if qualityeligible else None,oracle_worst_gain=float(np.nanmin(delta)) if qualityeligible else None,oracle_average_gain=float(np.nanmean(delta)) if qualityeligible else None,positive_profile_fraction=float(np.mean(delta[1:]>1e-6)) if qualityeligible else None,top_choice_oracle_range=float(np.ptp(metrics['pdms'])),native_eligible=bool(np.isfinite(metrics['native'][0]))))
 if e['dense5']:
  winner=int(base.argmax());runner=int(ids[1]);values=np.c_[p['scores'][:,winner]-p['scores'][:,runner],p['logits'][:,winner,:3]];ix=np.ravel_multi_index(np.rint((p['profiles']+1)*2).astype(int).T,(5,)*5);ordered=np.empty_like(values);ordered[ix]=values;fractions,total=anova(ordered.astype('float64').reshape((5,)*5+(4,)))
  for j,name in enumerate(['score_margin','NOC_logit','DAC_logit','DDC_logit']):orders.append(dict(token=e['token'],log=e['log'],variable=name,variance=float(total[j]),fractions=fractions[:,j].tolist()))
 print('INTERIM_SCENE',e['token'],flush=True)
summary=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scope='INTERIM DEVELOPMENT ONLY; incomplete convenience snapshot. No official test outcome opened. Oracle-best gain is optimistic descriptive ceiling, not deployable gain.',scenes=len(rows),logs=len({e['log'] for e in rows}),dense_scenes=sum(e['dense5'] for e in rows),correlation=dict(n=len(cor),mean_abs=float(abs(cor).mean()),positive_ge_point7=float(np.mean(cor>=.7)),negative_le_minuspoint7=float(np.mean(cor<=-.7)),weak_abs_le_point3=float(np.mean(abs(cor)<=.3))),dimensions=dict(mean=float(np.mean([x['effective_dimension'] for x in dims])),median=float(np.median([x['effective_dimension'] for x in dims])),first_pc_mean=float(np.mean([x['first_component_fraction'] for x in dims]))),energy80_window_fraction_mean=float(np.mean(concentration)),top5_camera_counts=camera,mean_full_blur_response_by_side=dosemeans,profile_response_means={k:float(np.mean([x[k] for x in responses])) for k in ['critical','random']},winner_change_profile_fraction={k:float(np.mean([x['change_fraction'] for x in topchanges if x['kind']==k])) for k in ['critical','random']},conditional_sign_change={name:dict(feature_scene_pairs=len(vals),any_sign_flip=float(np.mean([x['opposite_sign_fraction']>0 for x in vals if x['opposite_sign_fraction'] is not None])),mean_opposite_context_fraction=float(np.mean([x['opposite_sign_fraction'] for x in vals if x['opposite_sign_fraction'] is not None]))) for name in ['score_margin','NOC_logit','DAC_logit','DDC_logit'] for vals in [[x for x in r['conditional_sign_changes'] if x['variable']==name]]},anova_mean={name:np.mean([x['fractions'] for x in orders if x['variable']==name],axis=0).tolist() for name in ['score_margin','NOC_logit','DAC_logit','DDC_logit']},oracle_scenes=len(oracle),quality_eligible_scenes=sum(x['eligible'] for x in oracle),oracle_per_scene=oracle,profile_response_per_scene=responses,anova_per_scene=orders)
(out/'INTERIM_DIGEST.json').write_text(json.dumps(summary,indent=2));print('INTERIM_DIGEST',json.dumps({k:v for k,v in summary.items() if not k.endswith('per_scene')},indent=2),flush=True)
