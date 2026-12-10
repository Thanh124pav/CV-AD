import os,sys
from pathlib import Path
import numpy as np,torch
P=Path('/mnt/data/thanhpv/CV-AD');sys.path.insert(0,str(P/'SparseDriveV2'))
from navsim.agents.sparsedrive.sparsedrive_config import SparseDriveConfig
from navsim.agents.sparsedrive.sparsedrive_model import SparseDriveModel
config=SparseDriveConfig();config.bkb_path=str(P/'weights_fixed/resnet34.bin');config.path_anchor=str(P/'weights_fixed/path.npy');config.velocity_anchor=str(P/'weights_fixed/velocity.npy');config.trajectory_anchor=str(P/'weights_fixed/trajectory.npz')
model=SparseDriveModel(config)
s=torch.load(P/'weights_fixed/sparsedrive_navsimv2_90p3.ckpt',map_location='cpu',weights_only=True)['state_dict'];prefix='agent._sparsedrive_model.'
msg=model.load_state_dict({k[len(prefix):]:v for k,v in s.items() if k.startswith(prefix)},strict=True);print('SparseDrive strict load',msg,flush=True)
model.cuda().eval()
with torch.inference_mode():
 features={'camera_feature':{'imgs':torch.zeros(1,3,3,256,512,device='cuda'),'projection_mat':torch.eye(4,device='cuda')[None,None].repeat(1,3,1,1),'image_wh':torch.tensor([512,256],device='cuda').float()[None,None].repeat(1,3,1)},'status_feature':torch.zeros(1,8,device='cuda')}
 out=model(features,{})
 print('SparseDrive outputs',out[0].keys(),out[0]['trajectory'].shape,flush=True)
print('SPARSEDRIVE SMOKE OK',flush=True)
