import json,hashlib
from pathlib import Path
import numpy as np,torch
from build_bank import P,R as OLD,D,corridor_weights,pooled_features
from navsim.agents.utils import cem_utils as cu
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
@torch.inference_mode()
def main():
 root=R/'candidate_bank_common';root.mkdir(exist_ok=True);selection={}
 for e in json.loads((D/'manifest.json').read_text())['scenes']:
  token=e['token'];target=root/f'{token}.npz'
  with np.load(OLD/'candidate_bank'/f'{token}.npz') as b,np.load(OLD/'cross_bank'/f'{token}_gtrs.npz') as c,np.load(OLD/'cross_bank'/f'{token}_drivor.npz') as drv:
   source=c['sources'];take=np.concatenate([np.where(source=='native')[0],np.where(source=='independent')[0][::4],np.where(source=='cem')[0][::8],np.where(source=='cem_mean')[0],np.where(source=='gtrs_native_top64')[0]])
   take=np.sort(np.unique(take));selection[token]=take.tolist()
   if target.exists():continue
   out={k:b[k] for k in b.files};original=len(b['trajectories']);tr=c['trajectories40'][:,4::5];extra=torch.from_numpy(tr[original:]).cuda()
   w=corridor_weights(extra,b['ks'],b['rts'])
   out.update(trajectories=tr,trajectories40=c['trajectories40'],sources=source,generation=np.concatenate([b['generation'],np.full(len(extra),-1)]),native_distance=drv['drivor_distance'],baseline=drv['drivor_score'],visible_cells=np.concatenate([b['visible_cells'],w.sum((1,2,3)).cpu().numpy()]))
   for depth in [3,6,9,12]:
    g,l,rand=pooled_features(torch.from_numpy(b[f'patches_{depth}']).cuda(),w)
    out[f'local_{depth}']=np.concatenate([b[f'local_{depth}'],l.cpu().half().numpy()]);out[f'random_{depth}']=np.concatenate([b[f'random_{depth}'],rand.cpu().half().numpy()])
   ctrl=cu.proposals_to_controls(extra[None],torch.tensor([float(b['ego'][-1,3])],device='cuda'),.5)[0]
   feasible=((ctrl[...,0].abs()<=6.1)&(ctrl[...,1].abs()<=1.43)).all(-1).cpu().numpy();out['feasible_control_envelope']=np.concatenate([b['feasible_control_envelope'],feasible])
   ids=[hashlib.sha256(np.round(t,4).tobytes()).hexdigest()[:20] for t in c['trajectories40'][original:]];out['candidate_ids']=np.concatenate([b['candidate_ids'],ids])
   np.savez_compressed(target,**out)
  print('V2 COMMON BANK',token,len(tr),'labelled',len(take),flush=True)
 (R/'configs/labelled_candidate_indices.json').write_text(json.dumps(selection,indent=2))
 link=R/'candidate_bank'
 if link.is_symlink():link.unlink();link.symlink_to(root)
 with (R/'protocol.md').open('a') as f:f.write('''\n### Throughput adjustment — 2026-12-09 02:18 UTC, no held-out ranking inspected\nFull v2 official oracle throughput measured 44–141 seconds/scene on 577 candidates. To obtain results sooner while preserving every scene/log, label a deterministic 201-candidate subset per scene: all 64 DrivoR natives, every fourth independent perturbation (32), every eighth CEM sample retaining all 5 generations (40), CEM mean (1), and all 64 GTRS native diagnostic candidates. The full common bank remains 577 candidates, with exact same fixed original-model scoring context for every edit; unlabelled candidates have NaN oracle and are excluded from training/metrics. No oracle-dependent selection. Native initial generator and full CEM 5x64 remain unchanged. GTRS and DrivoR now train/evaluate on identical 201 labelled IDs, same raw v2 target. Reuse already computed complete oracles by masking to the same IDs; no scene dropped based on labels. Raw scores/features for all 577 retained.\n''')
if __name__=='__main__':main()
