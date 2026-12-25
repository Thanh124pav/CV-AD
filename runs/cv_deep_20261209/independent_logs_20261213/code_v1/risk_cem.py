"""Validation-selected risk attenuation, tested in unchanged CEM on fresh logs.
Generator, anchors, random seeds, 5x64 samples and elite8 unchanged.
Two score scales separate attenuation from comfort-cost relative weighting.
No fresh oracle is accessed here.
"""
from common import *
from scipy.special import expit
from build_bank import load_model,image_input
from navsim.agents.utils import cem_utils as cu
import argparse

def select_and_calibrate():
 rows=json.loads((R/'metrics/risk_calibration_diagnosis.json').read_text())['per_scene'];val=[x for x in rows if x['split']=='val'];baseline={k:float(np.nanmean([x[k] for x in val if x['strength']==1])) for k in ['ooc','native','regret']};eligible=[]
 for strength in [0,.1,.25,.5,1,2]:
  take=[x for x in val if x['strength']==strength];m={k:float(np.nanmean([x[k] for x in take])) for k in ['ooc','native','regret']}
  if m['ooc']>=baseline['ooc']+.02 and m['native']>=baseline['native']-.01 and m['regret']<baseline['regret']:eligible.append((m['regret'],strength,m))
 if not eligible:raise RuntimeError('Risk attenuation did not pass validation gate')
 _,strength,metrics=min(eligible);orig=[];new=[]
 for e in ROWS:
  if e['split']!='train':continue
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.isfinite(o['oracle']);z=np.load(OLD/'metrics'/f"{e['token']}_original_components.npz");risk=sum(w*np.log(expit(z[k][keep]).clip(1e-8,1)) for w,k in [(10,'no_at_fault_collisions'),(13,'drivable_area_compliance'),(6,'driving_direction_compliance')]);s=b['baseline'][keep];orig.append(s);new.append(s+(strength-1)*risk)
 orig=np.concatenate(orig);new=np.concatenate(new);scale=float(orig.std()/max(new.std(),1e-6));offset=float(orig.mean()-scale*new.mean());config=dict(strength=strength,train_scale=scale,train_offset=offset,validation=metrics,baseline_validation=baseline,rule='Select risk strength using old validation joint gate and regret, before independent fresh labels. Two CEM scales: raw and train-moment calibrated. No fresh tuning.',original_weights=dict(noc=10,dac=13,ddc=6,ttc=14,ep=15,comfort=2));dump(R/'configs/risk_cem_selected.json',config);return config

@torch.inference_mode()
def run(root):
 torch.set_num_threads(4);config=select_and_calibrate();model=load_model();capture={}
 def hook(m,inp,out):capture.update({k:v for k,v in out[0].items()})
 h=model.scorer.register_forward_hook(hook);rows=json.loads((root/'data/manifest.json').read_text())['scenes'];folder=root/'risk_cem';folder.mkdir(exist_ok=True)
 for n,e in enumerate(rows):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(root/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));ego=torch.tensor(b['ego'],device='cuda')[None];et=model.hist_encoding(ego[:,-1])[:,None];native=torch.tensor(b['native'],device='cuda')[None];anchor=torch.tensor(b['anchor'],device='cuda')[None];speed,past_a,past_omega=__import__('build_bank').dcs._boundary_from_ego_status(ego,.5);out=dict(anchor=b['anchor'],original_toad=b['toad'])
  for calibrated in [False,True]:
   label='attenuated_calibrated' if calibrated else 'attenuated_raw';scale=config['train_scale'] if calibrated else 1.;offset=config['train_offset'] if calibrated else 0.
   def score(tr):
    original=model._score_trajectories(tr,scene,et);risk=sum(w*F.logsigmoid(capture[k]) for w,k in [(10,'no_at_fault_collisions'),(13,'drivable_area_compliance'),(6,'driving_direction_compliance')]);return (original+(config['strength']-1)*risk)*scale+offset
   import torch.nn.functional as F
   torch.manual_seed(2);torch.cuda.manual_seed_all(2);trace=[];cem,cs,_=cu.cem_optimize(score,native,speed,past_a,past_omega,init_traj=anchor,num_iterations=5,num_samples=64,num_elites=8,trace=trace);anchor_score=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,past_a,past_omega,.5).squeeze(1);selected=torch.where((cs>anchor_score)[:,None,None],cem,anchor)
   out[label]=selected[0].cpu().numpy();out[label+'_cem_mean']=cem[0].cpu().numpy();out[label+'_selected_objective']=cs.cpu().numpy()
   # Record all sampled trajectories and scores for actual unchanged optimizer audit.
   for gi,generation in enumerate(trace):
    for k,v in generation.items():
     if isinstance(v,torch.Tensor):out[f'{label}_gen{gi}_{k}']=v.cpu().numpy()
  np.savez_compressed(target,**out);print('RISK_CEM',n+1,e['token'],'lambda',config['strength'],flush=True)
 h.remove()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();run(Path(a.root))
