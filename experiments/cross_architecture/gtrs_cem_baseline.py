"""Portable unmodified CEM control for official GTRS-Aug coarse teacher.
Not a claim of reproducing the exact TOAD Table V checkpoint/implementation.
"""
import json,time,sys
import numpy as np,torch
from gtrs_real import P,R as OLD,D,load_model,images,compose
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
import navsim.agents.utils as utils
utils.__path__.append(str(P/'TOAD/drivor_cem_portable/navsim/agents/utils'))
from navsim.agents.utils import cem_utils as cu
@torch.inference_mode()
def main():
 model=load_model();h=model._trajectory_head;vocab=h.vocab[None];rows=json.loads((D/'manifest.json').read_text())['scenes'];root=R/'downstream';root.mkdir(exist_ok=True)
 for n,e in enumerate(rows):
  token=e['token'];target=root/f'{token}_gtrs_original.npz'
  if target.exists():continue
  b=np.load(R/'candidate_bank'/f'{token}.npz');raw=torch.from_numpy(b['ego'])[None].cuda();ego=raw[:,-1]
  statusinput=torch.cat([ego[:,7:],ego[:,3:7]],-1);status=model._status_encoding(statusinput)[:,None];memory=model.img_feat_blc_dict(images(e))['avg_feat']+model._keyval_embedding.weight[None]
  native_tokens=h.transformer(h.encoder(h.pos_embed(vocab.flatten(-2))),memory)+status;native_logits={k:head(native_tokens).squeeze(-1) for k,head in h.heads.items()};native_scores=compose(native_logits)
  ids=native_scores[0].topk(64).indices;native=vocab[:,ids];best=vocab[:,native_scores[0].argmax()]
  def score(tr):
   context=torch.cat([vocab,tr],1);encoded=h.encoder(h.pos_embed(context.flatten(-2)));pred=h.transformer(encoded,memory)+status
   return compose({k:head(pred).squeeze(-1) for k,head in h.heads.items()})[:,8192:]
  speed=raw[:,-1,3];past_a=raw[:,-1,5];past_omega=cu.wrap_angle(raw[:,-1,2]-raw[:,-2,2])/.5
  torch.manual_seed(2);torch.cuda.manual_seed_all(2);trace=[]
  traj,cs,_=cu.cem_optimize(score,native,speed,past_a,past_omega,init_traj=best,dt=.1,num_iterations=5,num_samples=64,num_elites=8,trace=trace)
  anchor_full=score(best[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(best[:,None],speed,past_a,past_omega,.1).squeeze(1);use=cs>anchor_full;selected=torch.where(use[:,None,None],traj,best)
  out=dict(trajectory=selected[0].cpu().numpy(),anchor=best[0].cpu().numpy(),cem_mean=traj[0].cpu().numpy(),cem_score=cs.cpu().numpy(),anchor_full=anchor_full.cpu().numpy(),use_cem=use.cpu().numpy(),native_ids=ids.cpu().numpy())
  for t in trace[1:]:out[f'gen{t["iter"]}_trajectories']=t['samples_traj'][0].numpy();out[f'gen{t["iter"]}_combined_scores']=t['scores'][0].numpy()
  np.savez_compressed(target,**out);print('GTRS PORTABLE CEM',n+1,token,flush=True)
 print('GTRS PORTABLE CEM COMPLETE',flush=True)
if __name__=='__main__':main()
