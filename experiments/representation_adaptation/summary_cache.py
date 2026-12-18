"""Audit the actual summary-token path at backbone depths, then scorer decoder depths."""
from common import *
from build_bank import load_model,image_input
@torch.inference_mode()
def run():
 torch.set_num_threads(4);model=load_model();vit=model.image_backbone.model.lora_vit;folder=R/'summary_path';folder.mkdir(exist_ok=True);capture={};handles=[]
 for d in [3,6,9,12]:
  def hook(m,inp,out,d=d):capture[d]=out[:,:16].detach().clone()
  handles.append(vit.blocks[d-1].register_forward_hook(hook))
 for n,e in enumerate(ROWS):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));tr=torch.tensor(b['trajectories'],device='cuda')[None];et=model.hist_encoding(torch.tensor(b['ego'][-1],device='cuda')[None])[:,None];out={}
  for d in [3,6,9,12]:
   summary=vit.norm(capture[d]);memory=model.image_backbone.neck(summary).reshape(1,64,-1)
   if d==12:assert torch.allclose(memory,scene,atol=2e-5)
   out[f'summary_{d}']=summary.cpu().half().numpy();x=model.pos_embed(tr.flatten(-2))
   for dec,layer in enumerate(model.scorer_attention.layers,1):x=layer(x,memory);out[f'b{d}_decoder_{dec}']=(x+et)[0].cpu().half().numpy()
  np.savez_compressed(target,**out);print('SUMMARY_PATH',n+1,e['token'],flush=True)
 for h in handles:h.remove()
if __name__=='__main__':run()
