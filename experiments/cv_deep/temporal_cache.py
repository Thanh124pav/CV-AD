"""History memory + current-pixel backward flow + SIFT/RANSAC affine compensation.
Residual flow is a motion cue, NOT calibrated 3D object velocity.
Version 2 fixes previous-coordinate flow pooling and unstable projective denominators.
Reuse valid image memories; recompute only CPU motion features for old cache files.
"""
from common import *
import pickle,cv2
from PIL import Image
from build_bank import load_model,image_input,corridor_weights
CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def flow_pair(previous,current):
 a=cv2.resize(cv2.cvtColor(previous,cv2.COLOR_RGB2GRAY),(574,336));b=cv2.resize(cv2.cvtColor(current,cv2.COLOR_RGB2GRAY),(574,336))
 # Backward flow is anchored at CURRENT pixels, matching the current corridor.
 flow=cv2.calcOpticalFlowFarneback(b,a,None,.5,3,21,5,7,1.5,0);sift=cv2.SIFT_create(nfeatures=1000);kc,dc=sift.detectAndCompute(b,None);kp,dp=sift.detectAndCompute(a,None);affine=np.array([[1.,0.,0.],[0.,1.,0.]]);inliers=0;matches=0;valid=False
 if dc is not None and dp is not None and len(dp)>=2:
  pairs=cv2.BFMatcher().knnMatch(dc,dp,k=2);good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<.75*n.distance];matches=len(good)
  if len(good)>=8:
   p=np.float32([kc[m.queryIdx].pt for m in good]);q=np.float32([kp[m.trainIdx].pt for m in good]);estimate,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3.)
   if estimate is not None and mask is not None:
    count=int(mask.sum());scale=float(np.linalg.norm(estimate[0,:2]));valid=count>=8 and count/len(good)>=.25 and .5<scale<2 and np.linalg.norm(estimate[:,2])<200
    if valid:affine=estimate;inliers=count
 yy,xx=np.mgrid[:336,:574];xy=np.stack([xx,yy],-1);points=np.concatenate([xy,np.ones((336,574,1))],-1);background=points@affine.T-xy;residual=flow-background
 # Limit gross flow outliers without selecting thresholds using oracle outcomes.
 combined=np.clip(np.concatenate([flow,residual],-1),-200,200).astype('float32');small=cv2.resize(combined,(21,12),interpolation=cv2.INTER_AREA)/50
 assert np.isfinite(small).all() and np.abs(small).max()<=4.00001
 return small,dict(sift_matches=matches,ransac_inliers=inliers,compensator_valid=valid,flow_mean=float(np.linalg.norm(flow,axis=-1).mean()),residual_mean=float(np.linalg.norm(residual,axis=-1).mean()))
@torch.inference_mode()
def run():
 torch.set_num_threads(2);cv2.setNumThreads(1);model=None;folder=R/'temporal/cache';folder.mkdir(parents=True,exist_ok=True);logs={}
 for n,e in enumerate(ROWS):
  target=folder/f"{e['token']}.npz";mem=None
  if target.exists():
   with np.load(target) as previous:
    if int(previous.get('flow_version',0))>=2:continue
    mem=previous['memory'];timestamps=previous['timestamps']
  if e['log'] not in logs:logs[e['log']]=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'))
  frames=logs[e['log']]
  if mem is None:
   if model is None:model=load_model()
   memories=[];timestamps=[]
   for i in range(e['index']-3,e['index']+1):
    f=frames[i];entry={**e,'index':i,'images':{c:f['cams'][c]['data_path'] for c in CAMS}};image,_,_=image_input(entry);memories.append(model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1))[0].cpu().half().numpy());timestamps.append(f['timestamp'])
   mem=np.stack(memories)
  raw=[]
  for i in [e['index']-1,e['index']]:raw.append([np.array(Image.open(P/'data/sensor_blobs'/frames[i]['cams'][c]['data_path']).convert('RGB').resize((1148,672))) for c in CAMS])
  flows=[];stats=[]
  for cam in range(4):f,stat=flow_pair(raw[0][cam],raw[1][cam]);flows.append(f);stats.append(stat)
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.isfinite(o['oracle']);weights=corridor_weights(torch.tensor(b['trajectories'][keep],device='cuda'),b['ks'],b['rts']).flatten(1).cpu().numpy();weights/=np.maximum(weights.sum(-1,keepdims=True),1);flow=np.stack(flows);candidate_flow=weights@flow.reshape(1008,4)
  temporary=target.with_suffix('.partial')
  with temporary.open('wb') as f:np.savez_compressed(f,memory=mem,flow=flow,candidate_flow=candidate_flow,timestamps=np.array(timestamps),flow_version=2,flow_stats=np.array([[s[k] for k in ['sift_matches','ransac_inliers','flow_mean','residual_mean','compensator_valid']] for s in stats]))
  temporary.replace(target);print('TEMPORAL_CACHE_V2',n+1,e['token'],'dt',np.diff(timestamps)/1e6,'motion',stats,flush=True)
 dump(R/'temporal/cache_complete.json',dict(scenes=len(ROWS),flow_version=2,scope='History-only 4 observations, backward flow at current pixels, RANSAC affine residual; not absolute velocity'))
if __name__=='__main__':run()
