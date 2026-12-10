import os,sys,json
from pathlib import Path
import torch
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143'
os.environ['NAVSIM_DEVKIT_ROOT']=str(P/'GTRS');os.environ['OPENSCENE_DATA_ROOT']=str(P/'data');os.environ['NAVSIM_TRAJPDM_ROOT']=str(P/'data');os.environ.pop('DP_PREDS',None)
sys.path.insert(0,str(P/'GTRS'))
from omegaconf import OmegaConf
from hydra.utils import instantiate
from navsim.agents.gtrs_aug.hydra_model import HydraModel
cfg=OmegaConf.load(P/'GTRS/navsim/planning/script/config/common/agent/gtrs_aug_vov.yaml').config
cfg.vov_ckpt=str(P/'weights_fixed/gtrs_teacher_backbone.pt');cfg.vocab_path=str(P/'GTRS/traj_final/8192.npy');cfg.training=False;cfg.only_ori_input=True;cfg.lab.use_first_stage_traj_in_infer=True
config=instantiate(cfg)
model=HydraModel(config)
state=torch.load(P/'weights_fixed/gtrs_aug_vov.ckpt',map_location='cpu',weights_only=True)['state_dict']
prefix='agent.model.teacher.model.';clean={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
msg=model.load_state_dict(clean,strict=True);print('GTRS strict load',msg,flush=True)
model.cuda().eval()
with torch.inference_mode():
 out=model({'camera_feature':torch.zeros(1,3,512,2048,device='cuda'),'status_feature':[torch.zeros(1,8,device='cuda')]})
 print('GTRS output',[(k,tuple(v.shape)) for k,v in out.items() if torch.is_tensor(v)],flush=True)
print('GTRS SMOKE OK',flush=True)
