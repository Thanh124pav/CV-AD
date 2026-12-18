import json,time
from pathlib import Path
import numpy as np,torch,cv2
import torch.nn.functional as F
from PIL import Image
from gtrs_real import P,R,D,load_model,compose
CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def stitch(images):
 raw=np.concatenate([images['CAM_L0'][28:-28,416:-416],images['CAM_F0'][28:-28],images['CAM_R0'][28:-28,416:-416]],axis=1)
 return torch.from_numpy(cv2.resize(raw,(2048,512))).permute(2,0,1)[None].float().cuda()/255
@torch.inference_mode()
def main():
 model=load_model();h=model._trajectory_head;vocab=h.vocab[None];rows=json.loads((D/'manifest.json').read_text())['scenes']
 for n,e in enumerate(rows):
  token=e['token'];target=R/'cross_bank'/f'{token}_gtrs_visual_depth.npz'
  if target.exists():continue
  t=time.monotonic();b=np.load(R/'candidate_bank'/f'{token}.npz');x=np.load(R/'cross_bank'/f'{token}_gtrs.npz');v=np.load(R/'metrics'/f'{token}_visual.npz')
  tr=torch.from_numpy(x['trajectories40'])[None].cuda();context=torch.cat([vocab,tr],1);encoded=h.encoder(h.pos_embed(context.flatten(-2)))
  ego=torch.from_numpy(np.concatenate([b['ego'][-1,7:],b['ego'][-1,3:7]]))[None].cuda();status=model._status_encoding(ego)[:,None]
  images={c:np.array(Image.open(D/'sensor_blobs'/e['images'][c]).convert('RGB')) for c in ['CAM_F0','CAM_L0','CAM_R0']}
  output={};taps={}
  def hook(depth):
   def fn(m,inp,out):taps[depth]=(out[:,8192:]+status).detach()
   return fn
  handles=[layer.register_forward_hook(hook(i+1)) for i,layer in enumerate(h.transformer.layers)]
  def score(ims):
   memory=model.img_feat_blc_dict(stitch(ims))['avg_feat']+model._keyval_embedding.weight[None]
   pred=h.transformer(encoded,memory)+status
   return compose({k:head(pred).squeeze(-1) for k,head in h.heads.items()})[0,8192:]
  clean=score(images)
  assert np.allclose(clean.cpu().numpy(),x['gtrs_score'],atol=1e-4)
  for depth,tap in taps.items():output[f'features_{depth}']=tap[0].cpu().half().numpy()
  for handle in handles:handle.remove()
  for maskname in ['critical','shifted','random']:
   for op in ['blur','sharpen']:
    edited={}
    for c,image in images.items():
     hh,ww=image.shape[:2];mask=cv2.resize(v[f'{maskname}_mask'][CAMS.index(c)],(ww,hh),interpolation=cv2.INTER_NEAREST)[...,None]
     blurry=cv2.resize(cv2.resize(image,(ww//16,hh//16)),(ww,hh)).astype(float)
     changed=blurry if op=='blur' else np.clip(image+.5*(image-blurry),0,255)
     edited[c]=(image*(1-mask)+changed*mask).astype('uint8')
    output[f'{maskname}_{op}']=score(edited).cpu().numpy()
  np.savez_compressed(target,**output)
  print('GTRS VISUAL/DEPTH',n+1,token,'seconds',round(time.monotonic()-t,2),flush=True)
 print('GTRS VISUAL/DEPTH COMPLETE',flush=True)
if __name__=='__main__':main()
