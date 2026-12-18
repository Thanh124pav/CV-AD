"""Post-hoc descriptive failure analysis, no refitting or method selection."""
import json,collections
from pathlib import Path
import numpy as np
from evaluate_study import bootstrap,compose
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2';rows=json.loads((P/'data/manifest.json').read_text())['scenes'];out=[];margin=[]
families=['d12_global_expanded','d12_local_expanded','d12_zero_expanded','drivor_decoder_d4_expanded','gtrs_d3_expanded']
files={name:[np.load(R/'predictions'/f'{name}_s{s}.npz') for s in [2,3,5]] for name in families}
for e in rows:
 if e['split']=='train':continue
 token=e['token'];b=np.load(R/'candidate_bank'/f'{token}.npz');o=np.load(R/'metrics'/f'{token}_oracle.npz');valid=np.isfinite(o['oracle']);oracle=o['oracle'][valid];comp=o['components'][valid]
 for model in ['drivor','gtrs']:
  source=b['sources'][valid];nat=source==('native' if model=='drivor' else 'gtrs_native_top64');i,j=np.triu_indices(len(oracle),1);diff=abs(oracle[i]-oracle[j]);ok=diff>1e-6
  for label,mask in [('native',nat[i]&nat[j]),('new',~nat[i]&~nat[j])]:
   selected=diff[mask&ok];margin.append(dict(token=token,split=e['split'],model=model,subset=label,n=int(len(selected)),mean=float(np.mean(selected)) if len(selected) else np.nan,median=float(np.median(selected)) if len(selected) else np.nan))
 methods={'drivor_original':[b['baseline'][valid]],'gtrs_original':[np.load(R/'cross_bank'/f'{token}_gtrs.npz')['gtrs_score'][valid]]}
 for name,preds in files.items():
  methods[name]=[f[token][valid,-1] for f in preds]
  methods[name+'__components']=[compose(f[token][valid],True) for f in preds]
 for name,scores in methods.items():
  selections=[int(s.argmax()) for s in scores];fields={}
  for index,k in enumerate(['no_collision','drivable_area','driving_direction','traffic_light','progress','ttc','lane_keeping','history_comfort']):fields[k]=float(np.mean([comp[i,index] for i in selections]))
  out.append(dict(token=token,log=e['log'],split=e['split'],method=name,zero_multiplier_rate=float(np.mean([np.prod(comp[i,:4])==0 for i in selections])),selected_pdms=float(np.mean([oracle[i] for i in selections])),**fields))
summary={}
for name in methods:
 for split in ['val','test']:
  rs=[e for e in out if e['method']==name and e['split']==split];summary[f'{name}/{split}']={k:bootstrap([e[k] for e in rs]) for k in ['zero_multiplier_rate','selected_pdms','no_collision','drivable_area','driving_direction','traffic_light','progress']}
ms={}
for model in ['drivor','gtrs']:
 for subset in ['native','new']:
  rs=[e for e in margin if e['model']==model and e['subset']==subset and e['split']=='test'];ms[f'{model}/{subset}']={k:bootstrap([e[k] for e in rs]) for k in ['mean','median']}
(R/'metrics/selection_error_summary.json').write_text(json.dumps(dict(selection=summary,oracle_margin=ms,posthoc=True),indent=2));(R/'metrics/selection_errors_per_scene.json').write_text(json.dumps(out,indent=2));print('SELECTION FAILURE ANALYSIS COMPLETE',flush=True)
