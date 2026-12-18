import json,numpy as np,torch
from build_bank import P,D,load_model,image_input
R=P/'runs/toad_visual_grounding_20261209_0143_v2'
@torch.inference_mode()
def main():
 model=load_model();capture={}
 def hook(m,inp,out):capture.update({k:v.detach() for k,v in out[0].items()})
 model.scorer.register_forward_hook(hook)
 for e in json.loads((D/'manifest.json').read_text())['scenes']:
  token=e['token'];target=R/'metrics'/f'{token}_original_components.npz'
  if target.exists():continue
  b=np.load(R/'candidate_bank'/f'{token}.npz');image,_,_=image_input(e);et=model.hist_encoding(torch.from_numpy(b['ego'][-1])[None].cuda())[:,None];scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));tr=torch.from_numpy(b['trajectories'])[None].cuda()
  scores=model._score_trajectories(tr,scene,et)[0].cpu().numpy();assert np.allclose(scores,b['baseline'],atol=1e-4)
  np.savez_compressed(target,**{k:v[0].cpu().numpy() for k,v in capture.items()});print('ORIGINAL COMPONENTS',token,flush=True)
if __name__=='__main__':main()
