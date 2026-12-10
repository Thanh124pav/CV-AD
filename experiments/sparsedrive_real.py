"""Exact SparseDriveV2 native evaluation. OOC original scorer is not exposed.
Native score features are sums of selected path/velocity embeddings, not f(tau).
No invented nearest-slot arbitrary scorer is used.
"""
import os,sys,json,pickle,time
from pathlib import Path
import numpy as np,torch
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143';D=P/'data';sys.path.insert(0,str(P/'SparseDriveV2'))
from navsim.agents.sparsedrive.sparsedrive_config import SparseDriveConfig
from navsim.agents.sparsedrive.sparsedrive_model import SparseDriveModel
from navsim.agents.sparsedrive.sparsedrive_features import SparseDriveFeatureBuilder
@torch.inference_mode()
def main():
 cfg=SparseDriveConfig();cfg.bkb_path=str(P/'weights_fixed/resnet34.bin');cfg.path_anchor=str(P/'weights_fixed/path.npy');cfg.velocity_anchor=str(P/'weights_fixed/velocity.npy');cfg.trajectory_anchor=str(P/'weights_fixed/trajectory.npz')
 model=SparseDriveModel(cfg);s=torch.load(P/'weights_fixed/sparsedrive_navsimv2_90p3.ckpt',map_location='cpu',weights_only=True)['state_dict'];prefix='agent._sparsedrive_model.'
 print('SD strict load',model.load_state_dict({k[len(prefix):]:v for k,v in s.items() if k.startswith(prefix)},strict=True),flush=True);model.cuda().eval()
 builder=SparseDriveFeatureBuilder(cfg);capture={};last=model._trajectory_head.decoder.layers[-1]
 def hook(m,inp,out):capture['trajectories']=out[0][4].flatten(1,2).detach()
 last.register_forward_hook(hook)
 for key,head in last.metric_heads.items():head.register_forward_hook(lambda m,i,o,k=key:capture.__setitem__(k,o.squeeze(-1).detach()))
 rows=json.loads((D/'manifest.json').read_text())['scenes']
 for n,e in enumerate(rows):
  token=e['token'];target=R/'cross_bank'/f'{token}_sparsedrive.npz'
  if target.exists():continue
  frame=pickle.load(open(D/'logs'/f"{e['log']}.pkl",'rb'))[e['index']]; info={}
  for c in cfg.cams:
   raw=frame['cams'][c.upper()];info[c]=dict(image_path=str(D/'sensor_blobs'/raw['data_path']),sensor2lidar_rotation=raw['sensor2lidar_rotation'],sensor2lidar_translation=raw['sensor2lidar_translation'],intrinsics=raw['cam_intrinsic'].copy(),distortion=raw['distortion'])
  feat=builder.get_camera_params(info);feat=builder.load_images(feat);feat=builder.resize_crop_flip_img(feat,True);feat=builder.normalize_img(feat);feat=builder.data_adapter(feat)
  camera={k:(v[None].cuda() if torch.is_tensor(v) else torch.from_numpy(v)[None].cuda() if isinstance(v,np.ndarray) else v) for k,v in feat.items()}
  ego=np.load(R/'candidate_bank'/f'{token}.npz')['ego'][-1];status=torch.from_numpy(np.concatenate([ego[7:],ego[3:7]]))[None].cuda()
  out,_=model({'camera_feature':camera,'status_feature':status},{})
  score=capture['no_at_fault_collisions'].sigmoid()*capture['drivable_area_compliance'].sigmoid()*capture['driving_direction_compliance'].sigmoid()*capture['traffic_light_compliance'].sigmoid()*(5*capture['time_to_collision_within_bound'].sigmoid()+5*capture['ego_progress'].sigmoid()+2*capture['lane_keeping'].sigmoid()+2*capture['history_comfort'].sigmoid())
  output={k:v[0].cpu().numpy() for k,v in capture.items()};output['scores']=score[0].cpu().numpy();output['selected']=out['trajectory'][0].cpu().numpy()
  np.savez_compressed(target,**output);print('SPARSEDRIVE REAL',n+1,token,flush=True)
 print('SPARSEDRIVE REAL COMPLETE',flush=True)
if __name__=='__main__':main()
