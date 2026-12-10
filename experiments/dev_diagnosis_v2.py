import json,sys
from pathlib import Path
import numpy as np
from ranking import rank_metrics
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
rows=[]
for e in json.loads((P/'data/manifest.json').read_text())['scenes']:
 if e['split']=='test':continue
 with np.load(R/'candidate_bank'/f"{e['token']}.npz") as b,np.load(R/'metrics'/f"{e['token']}_oracle.npz") as o,np.load(R/'metrics'/f"{e['token']}_visual.npz") as v:
  methods={'original':b['baseline']}
  cp=R/'metrics'/f"{e['token']}_context.npz"
  if cp.exists():
   with np.load(cp) as ctx:methods.update({k:ctx[k] for k in ctx.files})
  methods.update({k:v[k] for k in v.files if k.endswith('_blur') or k.endswith('_sharpen')})
  for method,score in methods.items():rows.append(dict(token=e['token'],split=e['split'],method=method,**rank_metrics(score,o['oracle'],b['sources'],b['native_distance'])))
summary={}
for method in sorted({r['method'] for r in rows}):
 values=[r for r in rows if r['split']=='val' and r['method']==method]
 summary[method]={k:float(np.nanmean([r[k] for r in values])) for k in ['native_acc','new_acc','regret']}
print(json.dumps(summary,indent=2),flush=True)
(R/'metrics/dev_diagnosis.json').write_text(json.dumps({'validation':summary,'per_scene':rows},indent=2))
