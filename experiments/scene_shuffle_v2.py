"""Route/ego-matched different-log visual correspondence negative control."""
import json,numpy as np,torch
from build_bank import P,R,D,load_model,image_input
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
@torch.inference_mode()
def main():
 rows=json.loads((D/'manifest.json').read_text())['scenes'];model=load_model();banks={e['token']:np.load(R/'candidate_bank'/f"{e['token']}.npz") for e in rows}
 scenes={}
 for e in rows:
  token=e['token'];image,_,_=image_input(e);scenes[token]=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1))
 donors={}
 for e in rows:
  token=e['token'];b=banks[token];ego=b['ego'][-1]
  candidates=[o for o in rows if o['split']==e['split'] and o['log']!=e['log']]
  donor=min(candidates,key=lambda o:100*(np.argmax(banks[o['token']]['ego'][-1,7:])!=np.argmax(ego[7:]))+abs(float(banks[o['token']]['ego'][-1,3]-ego[3])))
  donors[token]=donor['token'];et=model.hist_encoding(torch.from_numpy(ego)[None].cuda())[:,None];tr=torch.from_numpy(b['trajectories'])[None].cuda()
  clean=model._score_trajectories(tr,scenes[token],et)[0].cpu().numpy();assert np.allclose(clean,b['baseline'],atol=1e-4)
  shuffled=model._score_trajectories(tr,scenes[donor['token']],et)[0].cpu().numpy()
  np.savez_compressed(R/'metrics'/f'{token}_scene_shuffle.npz',original=clean,shuffled=shuffled,donor=np.array(donor['token']))
  print('SHUFFLE',token,donor['token'],flush=True)
 (R/'configs/scene_shuffle_donors.json').write_text(json.dumps(donors,indent=2))
if __name__=='__main__':main()
