"""Annotation-assisted diagnostics only. No GT objects are inference inputs to a method.
Masks test sensitivity with clean labels, NOT counterfactual correctness.
Object/trajectory interaction is a constant-velocity proximity proxy, not collision GT.
"""
import pickle,math
from common import *
from build_bank import load_model,image_input
import torch.nn.functional as F

def project(box,ks,rts):
 center=box[:3]; size=box[3:6];yaw=box[6];cs,sn=np.cos(yaw),np.sin(yaw)
 rot=np.array([[cs,-sn,0],[sn,cs,0],[0,0,1]])
 corners=np.array([[a,b,c] for a in [-.5,.5] for b in [-.5,.5] for c in [-.5,.5]])*size
 points=np.c_[corners@rot.T+center,np.ones(8)];out=[]
 for cam in range(4):
  q=points@rts[cam].T
  if (q[:,2]>.25).sum()<4:continue
  q=q[q[:,2]>.25];uv=q[:,:3]@ks[cam].T;uv=uv[:,:2]/uv[:,2:]
  lo=np.maximum(uv.min(0),0);hi=np.minimum(uv.max(0),[1148,672])
  if np.any(hi-lo<3):continue
  out.append((cam,lo,hi))
 return out

def run():
 torch.set_num_threads(4);model=load_model();model.eval();logs={}
 for n,e in enumerate(ROWS):
  target=R/'objects'/f"{e['token']}.npz"
  if target.exists():continue
  status('object_visual_audit',scene=n,total=len(ROWS))
  if e['log'] not in logs: logs[e['log']]=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'))
  frame=logs[e['log']][e['index']];ann=frame['anns'];boxes=np.asarray(ann['gt_boxes']);vel=np.asarray(ann['gt_velocity_3d'])
  bank=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");oracle=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")
  keep=np.where(np.isfinite(oracle['oracle']))[0];y=oracle['oracle'][keep];score=bank['baseline'][keep];tr=bank['trajectories'][keep]
  # Pair selected using labels ONLY for retrospective diagnosis; never a deployable intervention.
  a=int(np.argmax(score));b=int(np.argmax(y));pair=np.array([a,b]);t=np.arange(1,9)*.5
  future=boxes[None,:,None,:2]+vel[None,:,None,:2]*t[None,None,:,None]
  delta=tr[:,None,:,:2]-future;radius=np.linalg.norm(boxes[:,3:5],axis=-1)/2+1.
  dist=np.linalg.norm(delta,axis=-1).min(-1)-radius[None]
  relevance=(dist[a]<2)|(dist[b]<2)
  exclusive=(dist[a]<2)^(dist[b]<2)
  image,ks,rts=image_input(e); masks=np.zeros((3,4,12,21),np.float32)
  objrows=[]; roi_features={d:[] for d in [3,6,9,12]}
  for oi,box in enumerate(boxes):
   for cam,lo,hi in project(box,ks,rts):
    xy0=np.maximum(np.floor(lo/[1148,672]*[21,12]).astype(int),0);xy1=np.minimum(np.ceil(hi/[1148,672]*[21,12]).astype(int),[21,12]);x0,y0=xy0;x1,y1=xy1
    if x1<=x0 or y1<=y0:continue
    # Box projection is amodal and may include occluded/background pixels; preserve for stratification.
    objrows.append([oi,cam,*lo,*hi,float(np.linalg.norm(box[:2])),float(np.linalg.norm(vel[oi,:2])),float(relevance[oi]),float(exclusive[oi])])
    for d in roi_features:roi_features[d].append(bank[f'patches_{d}'][cam].reshape(12,21,384)[y0:y1,x0:x1].mean((0,1)))
    masks[0,cam,y0:y1,x0:x1]=np.maximum(masks[0,cam,y0:y1,x0:x1],float(relevance[oi]))
    masks[1,cam,y0:y1,x0:x1]=np.maximum(masks[1,cam,y0:y1,x0:x1],float(exclusive[oi]))
  # Equal row/area control for the relevance mask; same spatial frequency of editing.
  rng=np.random.default_rng(20261209+n)
  for c in range(4):
   for row in range(12):masks[2,c,row]=masks[0,c,row,rng.permutation(21)]
  labels=['relevant_objects','exclusive_objects','row_matched_control'];out={}
  trall=torch.from_numpy(bank['trajectories'])[None].cuda();ego=torch.from_numpy(bank['ego'][-1])[None].cuda();et=model.hist_encoding(ego)[:,None]
  with torch.inference_mode():
   scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));clean=model._score_trajectories(trall,scene,et)[0].float().cpu().numpy()
   assert np.allclose(clean,bank['baseline'],atol=2e-4), np.max(abs(clean-bank['baseline']))
   blur=F.interpolate(F.interpolate(image[0],(42,72),mode='bilinear',align_corners=False),(672,1148),mode='bilinear',align_corners=False)[None]
   out['clean']=clean
   for k,label in enumerate(labels):
    mask=F.interpolate(torch.from_numpy(masks[k])[:,None].cuda(),(672,1148),mode='nearest')[None]
    for op,replacement in [('blur',blur),('mean',torch.zeros_like(image))]:
     edited=image*(1-mask)+replacement*mask
     scene=model.image_backbone(edited,model.scene_embeds.repeat(1,1,1,1))
     out[label+'_'+op]=model._score_trajectories(trall,scene,et)[0].float().cpu().numpy()
  objs=np.asarray(objrows,dtype='float32').reshape(-1,10)
  out.update(objects=objs,boxes=boxes,velocity=vel,names=np.asarray(ann['gt_names']).astype(str),tracks=np.asarray(ann['track_tokens']).astype(str),masks=masks,pair_ids=keep[pair],labelled_ids=keep,oracle=y,components=oracle['components'][keep],sources=bank['sources'][keep],native_distance=bank['native_distance'][keep],object_distance_proxy=dist)
  for d,features in roi_features.items():out[f'roi_{d}']=np.asarray(features,dtype='float16').reshape(-1,384)
  np.savez_compressed(target,**out)
  print('OBJECT_AUDIT',n+1,e['token'],'objects',len(objs),'mask',masks.sum((1,2,3)).tolist(),flush=True)
 status('object_visual_audit_complete',total=len(ROWS))
if __name__=='__main__':run()
