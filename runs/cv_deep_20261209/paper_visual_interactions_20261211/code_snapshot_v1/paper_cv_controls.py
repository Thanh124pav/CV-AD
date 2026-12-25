"""Supplemental image-structure controls on48 frozen dense scenes, no oracle."""
from paper_cv_engine import *
import cv2

@torch.inference_mode()
def main():
 while not (OUT/'GPU_DONE.json').exists():time.sleep(15)
 torch.set_num_threads(4);model=load_model().eval().requires_grad_(False);rows=[e for e in json.loads((OUT/'data/manifest.json').read_text())['scenes'] if e['dense5']];folder=OUT/'cv_controls';folder.mkdir(exist_ok=True)
 for e in rows:
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  b=np.load(OUT/'banks'/f"{e['token']}.npz");p=np.load(OUT/'scenes'/e['token']/'profiles.npz');eng=Engine(model,e,b);regions=json.loads(str(p['top_regions']));scores=[];logits=[];metadata=[]
  for fi,r in enumerate(regions):
   cam,x,y=r['camera'],r['x'],r['y'];rgb=eng.rgb[:,cam:cam+1];blur=eng.blur[3][:,cam:cam+1];mask=torch.zeros((1,1,1,672,1148),device='cuda');mask[0,0,0,y:y+56,x:x+56]=eng.mask(r);delta=blur-rgb;mu=(mask*delta).sum((-1,-2),keepdim=True)/mask.sum();im=rgb[0,0].permute(1,2,0).cpu().numpy();bilateral=torch.tensor(cv2.bilateralFilter(im,15,.1,3),device='cuda').permute(2,0,1)[None,None];gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);g=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1))[y:y+56,x:x+56];order=np.argsort(g.reshape(-1),kind='stable');deltas={}
   rng=np.random.default_rng(fi+51);chosen={'edge_high':order[-784:],'edge_low':order[:784],'random_pixels':rng.choice(3136,784,replace=False)}
   for name,sel in chosen.items():
    small=torch.zeros(3136,device='cuda');small[torch.tensor(sel.copy(),device='cuda')]=1;sparse=torch.zeros_like(mask);sparse[0,0,0,y:y+56,x:x+56]=small.reshape(56,56);deltas[name]=mask*sparse*delta
   energy={name:float(value.square().mean().sqrt()) for name,value in deltas.items()};target_rms=min(energy.values())
   for name in list(deltas):deltas[name]*=target_rms/max(energy[name],1e-12)
   deltas.update(gaussian=mask*delta,mean_preserving=mask*(delta-mu),bilateral=mask*(bilateral-rgb))
   for name,change in deltas.items():
    changed=(rgb+change).clamp(0,1);image=eng.image[:,cam:cam+1]+(changed-rgb)/eng.std;parts=eng.parts.copy();parts[cam]=model.image_backbone(image,model.scene_embeds[:,cam:cam+1]);s,co=eng.score(torch.cat(parts,1));scores.append(s);logits.append(co);metadata.append(dict(feature=fi,kind=name,pixel_rms=float((changed-rgb).square().mean().sqrt()),roi_mean_shift=(changed-rgb)[0,0,:,y:y+56,x:x+56].mean((-1,-2)).cpu().numpy().tolist(),matched_sparse_target_rms=target_rms))
  tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,scores=np.array(scores),logits=np.array(logits),metadata=np.array(json.dumps(metadata)))
  tmp.replace(target);eng.close();print('PAPER_CV_CONTROLS',e['split'],e['token'],flush=True)
 dump(OUT/'CV_CONTROLS_DONE.json',dict(scenes=len(rows),control='Sobel high/low/random subsets have equal784pixels and matched perturbationRMS by downscaling to minimum energy. Gaussian/mean-preserving/bilateral report RMS separately. No oracle input.'))

if __name__=='__main__':main()
