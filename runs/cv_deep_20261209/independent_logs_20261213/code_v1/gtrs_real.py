"""Exact official GTRS-Aug teacher/coarse scorer; arbitrary 40-pose proposals.
Append common candidates to fixed vocabulary as official DP-combined interface does.
"""
import os,sys,time,json,pickle
from pathlib import Path
import numpy as np,torch,cv2
from PIL import Image
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143';D=P/'data'
os.environ.update(NAVSIM_DEVKIT_ROOT=str(P/'GTRS'),OPENSCENE_DATA_ROOT=str(D),NAVSIM_TRAJPDM_ROOT=str(D));os.environ.pop('DP_PREDS',None)
sys.path.insert(0,str(P/'GTRS'))
from hydra.utils import instantiate
from omegaconf import OmegaConf
from navsim.agents.gtrs_aug.hydra_model import HydraModel

def load_model():
 cfg=OmegaConf.load(P/'GTRS/navsim/planning/script/config/common/agent/gtrs_aug_vov.yaml').config
 cfg.vov_ckpt=str(P/'weights_fixed/gtrs_teacher_backbone.pt');cfg.vocab_path=str(P/'GTRS/traj_final/8192.npy');cfg.training=False;cfg.only_ori_input=True;cfg.lab.use_first_stage_traj_in_infer=True
 model=HydraModel(instantiate(cfg));state=torch.load(P/'weights_fixed/gtrs_aug_vov.ckpt',map_location='cpu',weights_only=True)['state_dict'];prefix='agent.model.teacher.model.'
 print('GTRS strict load',model.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)},strict=True),flush=True)
 return model.cuda().eval()
def images(e):
 ims={c:np.array(Image.open(D/'sensor_blobs'/e['images'][c]).convert('RGB')) for c in ['CAM_L0','CAM_F0','CAM_R0']}
 image=np.concatenate([ims['CAM_L0'][28:-28,416:-416],ims['CAM_F0'][28:-28],ims['CAM_R0'][28:-28,416:-416]],axis=1)
 return torch.from_numpy(cv2.resize(image,(2048,512))).permute(2,0,1)[None].float().cuda()/255

def compose(logits):
 return .02*logits['imi'].log_softmax(-1)+.1*F.logsigmoid(logits['traffic_light_compliance'])+.5*F.logsigmoid(logits['no_at_fault_collisions'])+.5*F.logsigmoid(logits['drivable_area_compliance'])+.3*F.logsigmoid(logits['driving_direction_compliance'])+6*(5*logits['time_to_collision_within_bound'].sigmoid()+5*logits['ego_progress'].sigmoid()+2*logits['lane_keeping'].sigmoid()+logits['history_comfort'].sigmoid()).log()
import torch.nn.functional as F

def interpolate(tr):
 # exact common horizon: append current state, linearly interpolate xy and unwrap headings.
 n=len(tr);result=np.empty((n,40,3),dtype='float32');old=np.arange(9)*.5;new=np.arange(1,41)*.1
 for i in range(n):
  points=np.concatenate([np.zeros((1,3)),tr[i]],0)
  for c in range(3):result[i,:,c]=np.interp(new,old,np.unwrap(points[:,c]) if c==2 else points[:,c])
 return result

@torch.inference_mode()
def main():
 model=load_model();h=model._trajectory_head;vocab=h.vocab.detach()[None];count=0
 rows=json.loads((D/'manifest.json').read_text())['scenes']
 (R/'cross_bank').mkdir(exist_ok=True)
 for e in rows:
  token=e['token'];target=R/'cross_bank'/f'{token}_gtrs.npz'
  if target.exists():continue
  t=time.monotonic();b=np.load(R/'candidate_bank'/f'{token}.npz');image=images(e)
  ego=torch.from_numpy(np.concatenate([b['ego'][-1,7:11],b['ego'][-1,3:7]])).float().cuda()[None]
  dic=model.img_feat_blc_dict(image);memory=dic['avg_feat']+model._keyval_embedding.weight[None];status=model._status_encoding(ego)[:,None]
  # Reproduce full-vocabulary coarse logits, then choose a fixed diagnostic top64 native subset.
  emb=h.encoder(h.pos_embed(vocab.flatten(-2)));out=h.transformer(emb,memory)+status
  native_logits={k:head(out).squeeze(-1) for k,head in h.heads.items()};native_score=compose(native_logits)[0]
  ids=native_score.topk(64).indices;own=vocab[0,ids]
  tr40=np.concatenate([interpolate(b['trajectories']),own.cpu().numpy()],0)
  common=torch.from_numpy(tr40)[None].cuda()
  # Same official path pos_embed->encoder->transformer for both vocabulary and arbitrary candidates.
  context=torch.cat([vocab,common],1)
  encoded=h.encoder(h.pos_embed(context.flatten(-2)))
  pred=h.transformer(encoded,memory)+status
  logits={k:head(pred).squeeze(-1) for k,head in h.heads.items()};score=compose(logits)[0,len(vocab[0]):]
  # Distances to entire GTRS native set on common 8-pose representation, computed in chunks.
  common8=common[0,:,4::5,:2];vocab8=vocab[0,:,4::5,:2];distance=[]
  for chunk in common8.split(64):distance.append((chunk[:,None]-vocab8[None]).norm(dim=-1).mean(-1).min(-1).values)
  outdict=dict(trajectories40=tr40,gtrs_score=score.cpu().numpy(),gtrs_native_ids=ids.cpu().numpy(),gtrs_native_scores=native_score[ids].cpu().numpy(),
               gtrs_distance=torch.cat(distance).cpu().numpy(),sources=np.concatenate([b['sources'],np.array(['gtrs_native_top64']*64)]),original_count=len(b['trajectories']))
  for key,val in logits.items():outdict['gtrs_'+key]=val[0,len(vocab[0]):].cpu().numpy()
  np.savez_compressed(target,**outdict);count+=1
  print('GTRS REAL',count,token,'seconds',round(time.monotonic()-t,2),'VRAM',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
 print('GTRS REAL COMPLETE',count,flush=True)
if __name__=='__main__':main()
