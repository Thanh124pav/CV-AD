"""Test evidence transport from patch tokens to summary tokens actually consumed by scorer.
Replace hidden tokens from an ego/route-matched DIFFERENT log at fixed depths.
Clean labels measure sensitivity; activation edits are not physical counterfactuals.
"""
from common import *
from build_bank import load_model,image_input
import torch.nn.functional as F
@torch.inference_mode()
def run():
 torch.set_num_threads(4);model=load_model();vit=model.image_backbone.model.lora_vit;prefix=16;patchstart=prefix+vit.num_prefix_tokens;gh,gw=vit.patch_embed.grid_size;folder=R/'token_transport';folder.mkdir(exist_ok=True)
 donors=json.loads((OLD/'configs/scene_shuffle_donors.json').read_text());entries={e['token']:e for e in ROWS}
 dump(R/'configs/token_path_audit.json',dict(summary_tokens_per_camera=prefix,vit_prefix_tokens=vit.num_prefix_tokens,patch_grid=[gh,gw],feature_pooling=model.image_backbone.use_feature_pooling,focus_front=model.image_backbone.focus_front_cam,mechanism='Scorer reads neck-projected first 16 summary tokens per camera, not all patch tokens. Final-block patch-only edits are a structural negative control.'))
 for n,e in enumerate(ROWS):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  status('token_transport',scene=n,total=len(ROWS));b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");objects=np.load(R/'objects'/f"{e['token']}.npz");image,_,_=image_input(e);donor_image,_,_=image_input(entries[donors[e['token']]])
  captured={};handles=[]
  for d in [3,6,9,12]:
   def capture(m,inp,out,d=d):captured[d]=out.detach().clone()
   handles.append(vit.blocks[d-1].register_forward_hook(capture))
  model.image_backbone(donor_image,model.scene_embeds.repeat(1,1,1,1))
  for h in handles:h.remove()
  tr=torch.from_numpy(b['trajectories'])[None].cuda();et=model.hist_encoding(torch.from_numpy(b['ego'][-1])[None].cuda())[:,None];out={'donor':np.array(donors[e['token']]),'clean':b['baseline']}
  masks=torch.from_numpy(objects['masks'][[0,2]]).cuda();masks=F.interpolate(masks.reshape(8,1,12,21),(gh,gw),mode='nearest').reshape(2,4,gh*gw).bool()
  for d in [3,6,9,12]:
   for kind in ['summary','all_patches','object_patches','control_patches']:
    if kind in ['object_patches','control_patches'] and not masks[0 if kind=='object_patches' else 1].any():out[f'd{d}_{kind}']=b['baseline'];continue
    def replace(m,inp,x):
     y=x.clone();don=captured[d]
     if kind=='summary':y[:,:prefix]=don[:,:prefix]
     elif kind=='all_patches':y[:,patchstart:]=don[:,patchstart:]
     else:
      mask=masks[0 if kind=='object_patches' else 1];y[:,patchstart:]=torch.where(mask[:,:,None],don[:,patchstart:],y[:,patchstart:])
     return y
    handle=vit.blocks[d-1].register_forward_hook(replace)
    try:
     scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));out[f'd{d}_{kind}']=model._score_trajectories(tr,scene,et)[0].cpu().numpy()
    finally:handle.remove()
  # Exact final-patch structural control catches hook/path mistakes.
  assert np.allclose(out['d12_all_patches'],b['baseline'],atol=2e-4)
  np.savez_compressed(target,**out);print('TOKEN_TRANSPORT',n+1,e['token'],flush=True)
if __name__=='__main__':run()
