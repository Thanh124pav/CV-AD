import json,time
from pathlib import Path
import numpy as np,torch
from build_bank import P,D,load_model,image_input
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
@torch.inference_mode()
def main():
 model=load_model();rows=json.loads((D/'manifest.json').read_text())['scenes']
 for n,e in enumerate(rows):
  token=e['token'];target=R/'metrics'/f'{token}_context.npz'
  if target.exists():continue
  b=np.load(R/'candidate_bank'/f'{token}.npz');image,_,_=image_input(e);scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));ego=torch.from_numpy(b['ego'][-1])[None].cuda();et=model.hist_encoding(ego)[:,None]
  tr=torch.from_numpy(b['trajectories']).cuda();native=torch.from_numpy(b['native']).cuda();independent=tr[torch.as_tensor(np.where(b['sources']=='independent')[0][::2],device='cuda')]
  assert len(independent)==64
  result={}
  for name,ref in [('native_reference',native),('independent_reference',independent),('single_query',native[:0])]:
   scores=[]
   for chunk in tr.split(64):
    batch=len(chunk);query=torch.cat([ref[None].expand(batch,-1,-1,-1),chunk[:,None]],1)
    scores.append(model._score_trajectories(query,scene.expand(batch,-1,-1),et.expand(batch,-1,-1))[:,-1])
   result[name]=torch.cat(scores).cpu().numpy()
  np.savez_compressed(target,**result);print('CONTEXT CONTROL',n+1,token,flush=True)
 print('CONTEXT COMPLETE',flush=True)
if __name__=='__main__':main()
