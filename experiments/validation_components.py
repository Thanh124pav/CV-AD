import json,numpy as np
from pathlib import Path
from ranking import rank_metrics
from evaluate_study import compose
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
rows=[e for e in json.loads((P/'data/manifest.json').read_text())['scenes'] if e['split']=='val'];result={}
for family in ['d12_global_expanded','d12_local_expanded','drivor_decoder_d4_expanded','gtrs_d3_expanded']:
 paths=[R/'predictions'/f'{family}_s{s}.npz' for s in [2,3,5]]
 if not all(p.exists() for p in paths):continue
 predictions=[np.load(p) for p in paths];gtrs=family.startswith('gtrs');values={'raw':[],'components':[]}
 for e in rows:
  token=e['token'];b=np.load(R/'candidate_bank'/f'{token}.npz');o=np.load(R/'metrics'/f'{token}_oracle.npz');source=np.where(b['sources']=='gtrs_native_top64','native','new') if gtrs else b['sources']
  for kind in values:
   metrics=[]
   for f in predictions:
    logits=f[token];score=compose(logits,True) if kind=='components' else logits[:,-1];m=rank_metrics(score,o['oracle'],source);metrics.append(m)
   values[kind].append({k:float(np.nanmean([m[k] for m in metrics])) for k in ['native_acc','new_acc','regret']})
 result[family]={kind:{k:float(np.nanmean([m[k] for m in ms])) for k in ['native_acc','new_acc','regret']} for kind,ms in values.items()}
print(json.dumps(result,indent=2),flush=True);(R/'metrics/validation_components.json').write_text(json.dumps(result,indent=2))
