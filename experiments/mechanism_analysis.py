import json,collections
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from evaluate_study import bootstrap,collapsed
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2';OLD=P/'runs/toad_visual_grounding_20261209_0143'
rows=json.loads((P/'data/manifest.json').read_text())['scenes'];results=[]
for e in rows:
 token=e['token'];b=np.load(R/'candidate_bank'/f'{token}.npz');o=np.load(R/'metrics'/f'{token}_oracle.npz')['oracle'];valid=np.isfinite(o);y=o[valid];rawsources=b['sources'][valid];ii,jj=np.triu_indices(len(y),1);dy=y[ii]-y[jj];eligible=abs(dy)>1e-6
 for model in ['drivor','gtrs']:
  if model=='drivor':score=b['baseline'][valid];v=np.load(R/'metrics'/f'{token}_visual.npz');native=rawsources=='native'
  else:
   g=np.load(R/'cross_bank'/f'{token}_gtrs.npz');score=g['gtrs_score'][valid];v=np.load(R/'cross_bank'/f'{token}_gtrs_visual_depth.npz');native=rawsources=='gtrs_native_top64'
  pairs=eligible&~native[ii]&~native[jj];margin=score[ii]-score[jj];sd=max(float(np.std(score)),1e-6);wrong=margin*dy<0;right=margin*dy>0
  for method in [k for k in v.files if k.endswith(('_blur','_sharpen'))]:
   edited=v[method][valid];newmargin=edited[ii]-edited[jj];change=abs(newmargin-margin)/sd
   results.append(dict(token=token,log=e['log'],split=e['split'],model=model,method=method,eligible_pairs=int(pairs.sum()),margin_change=float(change[pairs].mean()) if pairs.any() else np.nan,flip_rate=float((margin[pairs]*newmargin[pairs]<0).mean()) if pairs.any() else np.nan,error_region_change=float(change[pairs&wrong].mean()) if (pairs&wrong).any() else np.nan,correct_region_change=float(change[pairs&right].mean()) if (pairs&right).any() else np.nan,original_error=float(wrong[pairs].mean()) if pairs.any() else np.nan))
summary={}
for model,method in sorted({(e['model'],e['method']) for e in results}):
 data=[e for e in results if e['model']==model and e['method']==method and e['split']=='test']
 summary[f'{model}/{method}']={k:bootstrap([e[k] for e in data]) for k in ['margin_change','flip_rate','error_region_change','correct_region_change']}
 x=np.array([e['margin_change'] for e in data]);y=np.array([e['original_error'] for e in data]);ok=np.isfinite(x)&np.isfinite(y)
 summary[f'{model}/{method}']['error_sensitivity_spearman']=float(spearmanr(x[ok],y[ok]).statistic) if ok.sum()>2 and np.ptp(x[ok]) and np.ptp(y[ok]) else None
metricrows=json.loads((R/'metrics/per_scene.json').read_text());depth={}
for split in ['val','test']:
 gf=collapsed(metricrows,'gtrs_shared_ooc','gtrs_d3_expanded',split);gs=collapsed(metricrows,'gtrs_shared_ooc','gtrs_selected_expanded',split);df=collapsed(metricrows,'drivor_shared_ooc','drivor_decoder_d4_expanded',split);ds=collapsed(metricrows,'drivor_shared_ooc','drivor_decoder_selected_expanded',split);tokens=sorted(set(gf)&set(gs)&set(df)&set(ds))
 fixed=[gs[t]['new_acc']-gf[t]['new_acc'] for t in tokens];dynamic=[ds[t]['new_acc']-df[t]['new_acc'] for t in tokens];interaction=np.array(fixed)-np.array(dynamic);logs=[gf[t]['log'] for t in tokens]
 depth[split]=dict(fixed_gain=bootstrap(fixed),dynamic_gain=bootstrap(dynamic),fixed_minus_dynamic_gain=bootstrap(interaction),log_interaction=bootstrap(interaction,logs))
probe=json.loads((OLD/'metrics/probes.json').read_text())['per_scene'];probecontrast={}
for metric in ['rgb_mse','occupancy_ap','occupancy_auc']:
 a={e['token']:e[metric] for e in probe if e['depth']==3 and e['split']=='test' and metric in e};z={e['token']:e[metric] for e in probe if e['depth']==12 and e['split']=='test' and metric in e};tokens=sorted(set(a)&set(z));probecontrast[metric]=bootstrap([z[t]-a[t] for t in tokens])
(R/'metrics/mechanism_per_scene.json').write_text(json.dumps(results,indent=2));(R/'metrics/mechanism_summary.json').write_text(json.dumps(dict(visual=summary,aligned_depth_interaction=depth,final_minus_early_probe=probecontrast),indent=2))
print('MECHANISM ANALYSIS COMPLETE',flush=True)
