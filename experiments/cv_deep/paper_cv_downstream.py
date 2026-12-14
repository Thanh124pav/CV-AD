"""Frozen selected image profiles through unchanged CEM, paired three seeds."""
from paper_cv_engine import *
from build_bank import dcs
from navsim.agents.utils import cem_utils as cu

@torch.inference_mode()
def main():
 while not (OUT/'GPU_DONE.json').exists() or not (OUT/'TEST_PREDICTIONS_DONE.json').exists():time.sleep(15)
 torch.set_num_threads(4);model=load_model().eval().requires_grad_(False);rows=[e for e in json.loads((OUT/'data/manifest.json').read_text())['scenes'] if e['split']=='test' and e['dense5']];folder=OUT/'cem';folder.mkdir(exist_ok=True)
 for e in rows:
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(OUT/'banks'/f"{e['token']}.npz");z=np.load(OUT/'scenes'/e['token']/'profiles.npz');pred=np.load(OUT/'predictions/test'/f"{e['token']}.npz");eng=Engine(model,e,b);top=json.loads(str(z['top_regions']));ego=torch.tensor(b['ego'],device='cuda')[None];native=torch.tensor(b['native'],device='cuda')[None];anchor=torch.tensor(b['anchor'],device='cuda')[None];speed,pa,pw=dcs._boundary_from_ego_status(ego,.5);origscore=lambda tr:model._score_trajectories(tr,eng.original_memory,eng.et);nativebase=origscore(native);memories={'original':eng.original_memory};calibration={'original':(1.,0.)}
  for label,index in [('adaptive',int(pred['adaptive_index'])),('random_profile',int(pred['random_index']))]:
   vis=z['profiles'][index]
   if np.all(vis==0):memory=eng.original_memory
   else:
    parts=eng.parts.copy()
    for cam in range(4):
     rs=[(r,float(a)) for r,a in zip(top,vis) if r['camera']==cam and a!=0]
     if not rs:continue
     gate=torch.zeros((1,1,1,672,1148),device='cuda')
     for r,a in rs:gate[0,0,0,r['y']:r['y']+56,r['x']:r['x']+56]+=a*eng.mask(r)
     edited=(eng.rgb[:,cam:cam+1]+gate*(eng.rgb[:,cam:cam+1]-eng.blur[3][:,cam:cam+1])).clamp(0,1);im=eng.image[:,cam:cam+1]+(edited-eng.rgb[:,cam:cam+1])/eng.std;parts[cam]=model.image_backbone(im,model.scene_embeds[:,cam:cam+1])
    memory=torch.cat(parts,1)
   memories[label]=memory;editednative=model._score_trajectories(native,memory,eng.et);scale=float(nativebase.std()/editednative.std()) if nativebase.std()>1e-6 and editednative.std()>1e-6 else 1.;offset=float(nativebase.mean()-scale*editednative.mean());calibration[label]=(scale,offset)
  names=[];trajectories=[]
  for seed in [2,3,5]:
   for label in ['original','adaptive','random_profile']:
    memory=memories[label];scale,offset=calibration[label]
    def score(tr):return model._score_trajectories(tr,memory,eng.et)*scale+offset
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);tr,cs,_=cu.cem_optimize(score,native,speed,pa,pw,init_traj=anchor,num_iterations=5,num_samples=64,num_elites=8);asc=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,pa,pw,.5).squeeze(1);chosen=torch.where((cs>asc)[:,None,None],tr,anchor);names.append(label+f'_seed{seed}');trajectories.append(chosen[0].cpu().numpy())
  names.append('native_anchor');trajectories.append(b['anchor']);tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,names=np.array(names),trajectories=np.array(trajectories),calibration=np.array(json.dumps(calibration)),seed2_original_replay_max_error=np.array(float(abs(trajectories[0]-b['toad']).max())))
  tmp.replace(target);eng.close();print('PAPER_CEM',e['token'],flush=True)
 dump(OUT/'CEM_PREDICTIONS_DONE.json',dict(scenes=len(rows),seeds=[2,3,5],calibration='Per-scene original native64 mean/std matched by positive affine transform; no oracle. Controls relative comfort-cost scale. Selected image profile/mask fixed before search.'))

if __name__=='__main__':main()
