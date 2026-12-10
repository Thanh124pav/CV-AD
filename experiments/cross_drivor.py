import sys,json,time
from pathlib import Path
import numpy as np,torch
from build_bank import P,R,D,load_model,image_input
@torch.inference_mode()
def main():
 model=load_model();rows=json.loads((D/'manifest.json').read_text())['scenes']
 for e in rows:
  token=e['token'];target=R/'cross_bank'/f'{token}_drivor.npz'
  if target.exists():continue
  cross=np.load(R/'cross_bank'/f'{token}_gtrs.npz');b=np.load(R/'candidate_bank'/f'{token}.npz');img,ks,rts=image_input(e);ego=torch.from_numpy(b['ego'])[None].cuda()
  scene=model.image_backbone(img,model.scene_embeds.repeat(1,1,1,1));et=model.hist_encoding(ego[:,-1])[:,None]
  tr=torch.from_numpy(cross['trajectories40'][:,4::5])[None].cuda();scores=model._score_trajectories(tr,scene,et)[0]
  native=torch.from_numpy(b['native']).cuda();distance=(tr[0,:,None,:,:2]-native[None,:,:,:2]).norm(dim=-1).mean(-1).min(-1).values
  np.savez_compressed(target,drivor_score=scores.cpu().numpy(),drivor_distance=distance.cpu().numpy())
  print('CROSS DRIVOR',token,flush=True)
if __name__=='__main__':main()
