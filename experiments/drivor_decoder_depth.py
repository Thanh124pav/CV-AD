"""Functional-stage control: DrivoR scorer decoder prefixes, matching GTRS taps."""
import json,time
import numpy as np,torch
from build_bank import P,D,load_model,image_input
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
@torch.inference_mode()
def main():
 model=load_model();rows=json.loads((D/'manifest.json').read_text())['scenes']
 for n,e in enumerate(rows):
  token=e['token'];target=R/'cross_bank'/f'{token}_drivor_depth.npz'
  if target.exists():continue
  b=np.load(R/'candidate_bank'/f'{token}.npz');image,_,_=image_input(e);ego=torch.from_numpy(b['ego'][-1])[None].cuda();et=model.hist_encoding(ego)[:,None]
  scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));tr=torch.from_numpy(b['trajectories'])[None].cuda();x=model.pos_embed(tr.flatten(-2));out={}
  for depth,layer in enumerate(model.scorer_attention.layers,1):
   x=layer(x,scene);out[f'features_{depth}']=(x+et)[0].cpu().half().numpy()
  np.savez_compressed(target,**out);print('DRIVOR DECODER TAP',n+1,token,flush=True)
 print('DRIVOR DECODER TAPS COMPLETE',flush=True)
if __name__=='__main__':main()
