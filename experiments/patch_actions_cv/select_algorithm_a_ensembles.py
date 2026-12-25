"""Validation-only seed averaging and selection of neural A candidates."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,dump


def main():
    import numpy as np
    import torch
    from algorithm_a_runtime import Adapter
    from train_algorithm_a import load_data,aggregate,metrics
    from src.cv_algorithms.trajectory_reranker import calibrated_blend
    torch.set_num_threads(4)
    data=[r for r in load_data() if r['split']=='val']
    original=aggregate([metrics(r['original'].numpy(),r['y'].numpy(),r['components'].numpy(),r['sources']) for r in data])
    singles=json.loads((RUN/'ranking_selection.json').read_text())['candidates']
    choices=list(singles)
    for visual in (False,True):
        members=[c for c in singles if c['use_visual']==visual]
        name=('visual' if visual else 'numeric')+'_ensemble'
        config=dict(name=name,kind='ensemble',members=members,alpha=1.)
        adapter=Adapter(config,device='cpu')
        predictions=[adapter.predict(r['numeric'],r['global_'],r['local'].float()) for r in data]
        validation={}
        for alpha in [0.,.05,.1,.2,.35,.5,.75,1.]:
            per_scene=[]
            for row,p in zip(data,predictions):
                scores=calibrated_blend(row['original'],p,row['original'][row['native']],p[row['native']],alpha)
                per_scene.append(dict(token=row['token'],session=row['session'],**metrics(scores.numpy(),row['y'].numpy(),row['components'].numpy(),row['sources'])))
            validation[str(alpha)]=dict(mean=aggregate(per_scene),per_scene=per_scene)
        eligible=[]
        for alpha,record in validation.items():
            m=record['mean']
            if m['invalid']<=original['invalid']+1e-9 and m['quality']>=original['quality']-.005 and m['native']>=original['native']-.005:
                eligible.append((m['pdms'],m['quality'],float(alpha)))
        chosen=max(eligible)
        config.update(alpha=chosen[2],metrics=validation[str(chosen[2])]['mean'],use_visual=visual)
        folder=RUN/name;folder.mkdir(exist_ok=True)
        dump(folder/'selection.json',config);dump(folder/'validation.json',validation)
        choices.append(config)
        print('ENSEMBLE',config,flush=True)
    selected=[]
    for visual in (False,True):
        candidates=[c for c in choices if c['use_visual']==visual]
        selected.append(max(candidates,key=lambda c:(c['metrics']['pdms'],c['metrics']['quality'])))
    dump(RUN/'neural_e2e_candidates.json',dict(selected=selected,all_candidates=choices,baseline_validation=original))
    for c in selected:print('NEURAL_E2E_SELECTED',c['name'],c['metrics'],flush=True)


if __name__=='__main__':main()
