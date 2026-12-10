"""Retrospective highest-margin wrong OOC pair: object-exclusive visual sensitivity.
Annotation and clean oracle used for DIAGNOSIS ONLY; no inference method claim.
"""
from common import *
from object_audit import project
from build_bank import load_model,image_input
import torch.nn.functional as F
@torch.inference_mode()
def run():
 torch.set_num_threads(4);folder=R/'objects_pair';folder.mkdir(exist_ok=True);model=load_model()
 for n,e in enumerate(ROWS):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  z=np.load(R/'objects'/f"{e['token']}.npz");b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");ids=z['labelled_ids'];y=z['oracle'];s=z['clean'][ids];i,j=np.triu_indices(len(ids),1);ooc=(z['sources'][i]!='native')&(z['sources'][j]!='native');dy=y[i]-y[j];wrong=dy*(s[i]-s[j])<0
  eligible=ooc&wrong&(abs(dy)>.02)
  if not eligible.any():np.savez_compressed(target,eligible=False);continue
  # Strongest oracle-margin error; also save all covariates for margin-matched correct comparison.
  k=np.argmax(np.where(eligible,abs(dy),-1));a,c=int(i[k]),int(j[k]);dist=z['object_distance_proxy'];relevant=(dist[a]<2)|(dist[c]<2);exclusive=(dist[a]<2)^(dist[c]<2)
  image,ks,rts=image_input(e);mask=np.zeros((3,4,12,21),np.float32)
  for oi,box in enumerate(z['boxes']):
   for cam,lo,hi in project(box,ks,rts):
    x0,y0=np.maximum(np.floor(lo/[1148,672]*[21,12]).astype(int),0);x1,y1=np.minimum(np.ceil(hi/[1148,672]*[21,12]).astype(int),[21,12])
    if relevant[oi]:mask[0,cam,y0:y1,x0:x1]=1
    if exclusive[oi]:mask[1,cam,y0:y1,x0:x1]=1
  rng=np.random.default_rng(n+1709)
  for cam in range(4):
   for row in range(12):mask[2,cam,row]=mask[1,cam,row,rng.permutation(21)]
  tr=torch.from_numpy(b['trajectories'])[None].cuda();et=model.hist_encoding(torch.from_numpy(b['ego'][-1])[None].cuda())[:,None]
  blur=F.interpolate(F.interpolate(image[0],(42,72),mode='bilinear',align_corners=False),(672,1148),mode='bilinear',align_corners=False)[None];out={}
  for mi,name in enumerate(['relevant','exclusive','control']):
   if mask[mi].sum()==0:out[name]=z['clean'];continue
   m=F.interpolate(torch.from_numpy(mask[mi])[:,None].cuda(),(672,1148),mode='nearest')[None];altered=image*(1-m)+blur*m
   scene=model.image_backbone(altered,model.scene_embeds.repeat(1,1,1,1));out[name]=model._score_trajectories(tr,scene,et)[0].cpu().numpy()
  np.savez_compressed(target,eligible=True,pair_ids=ids[[a,c]],pair_oracle=y[[a,c]],clean=z['clean'],masks=mask,**out)
  status('wrong_pair_object_audit',scene=n,total=len(ROWS));print('WRONG_PAIR',n,e['token'],'margin',float(abs(dy[k])),'mask',mask.sum((1,2,3)),flush=True)
if __name__=='__main__':run()
