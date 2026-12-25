"""Keep spatial patch tokens; explicit past optical flow is a history-only CV cue."""
from common import *
from build_bank import load_model,image_input
from gradient_cache import luminance,spatial
from object_audit import project
import cv2,pickle
import torch.nn.functional as F
G=R/'intensity_gradient';D=G/'dense';D.mkdir(exist_ok=True);CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
@torch.inference_mode()
def run():
 torch.set_num_threads(2);cv2.setNumThreads(1);windows=json.loads((G/'windows.json').read_text());anchors={e['token']:e for e in ROWS};model=load_model();vit=model.image_backbone.model.lora_vit;start=16+vit.num_prefix_tokens;gh,gw=vit.patch_embed.grid_size;captured={};handles=[];logs={};entries={}
 for depth in [3,12]:
  def tap(m,inp,x,depth=depth):
   y=F.layer_norm(x,(x.shape[-1],))[:,start:].reshape(4,gh,gw,384).permute(0,3,1,2);captured[depth]=F.adaptive_avg_pool2d(y,(12,21)).permute(0,2,3,1).cpu().half().numpy()
  handles.append(vit.blocks[depth-1].register_forward_hook(tap))
 for log in sorted({w['log'] for w in windows}):
  logs[log]=pickle.load(open(P/'data/logs'/f'{log}.pkl','rb'))
  for w in [w for w in windows if w['log']==log]:
   for i in [w['index']-1,w['index']]:
    f=logs[log][i];entries[f['token']]={**w,'index':i,'token':f['token'],'images':{c:f['cams'][c]['data_path'] for c in CAMS}}
 for n,(token,e) in enumerate(entries.items()):
  path=D/f'{token}.npz'
  if path.exists():continue
  if not all((P/'data/sensor_blobs'/v).exists() for v in e['images'].values()):continue
  im,_,_=image_input(e);model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1));tmp=path.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**{f'patch{d}':captured[d] for d in [3,12]})
  tmp.replace(path)
  if n%40==0:print('DENSE_PATCH_CACHE',n+1,len(entries),flush=True)
 for handle in handles:handle.remove()
 meta=[]
 for n,w in enumerate(windows):
  frames=logs[w['log']];i=w['index'];prev=frames[i-1]['token'];file=D/f"{w['token']}.npz"
  if not file.exists():continue
  e=anchors[w['anchor']];b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");roi=np.zeros((8,4,12,21),np.float32);flows=[];physics=[]
  for cam in CAMS:
   a=P/'data/sensor_blobs'/frames[i-1]['cams'][cam]['data_path'];c=P/'data/sensor_blobs'/frames[i]['cams'][cam]['data_path']
   if not a.exists():flows.append(np.zeros((12,21,2),np.float32));physics.append(np.zeros((12,21),np.float32));continue
   previous=luminance(a).astype('float32');current=luminance(c).astype('float32');dt=(frames[i]['timestamp']-frames[i-1]['timestamp'])/1e6;flow=cv2.calcOpticalFlowFarneback((current*255).astype('uint8'),(previous*255).astype('uint8'),None,.5,3,11,3,5,1.2,0)/dt;gradx=cv2.Sobel(current,cv2.CV_32F,1,0,ksize=3,scale=1/8);grady=cv2.Sobel(current,cv2.CV_32F,0,1,ksize=3,scale=1/8);flows.append(cv2.resize(flow,(21,12),interpolation=cv2.INTER_AREA));physics.append(cv2.resize(gradx*flow[...,0]+grady*flow[...,1],(21,12),interpolation=cv2.INTER_AREA))
  for h in range(1,9):
   ann=frames[i+h]['anns']
   for box,velocity in zip(ann['gt_boxes'],ann['gt_velocity_3d']):
    if np.linalg.norm(box[:2])>30 or np.linalg.norm(velocity[:2])<.5:continue
    for cam,lo,hi in project(box,b['ks'],b['rts']):
     x0,y0=np.maximum(np.floor(lo/[1148,672]*[21,12]).astype(int),0);x1,y1=np.minimum(np.ceil(hi/[1148,672]*[21,12]).astype(int),[21,12]);roi[h-1,cam,y0:y1,x0:x1]=1
  np.savez_compressed(D/f"{w['token']}_cues.npz",flow=np.stack(flows).astype('float32'),photometric_It=np.stack(physics).astype('float32'),moving_object_roi=roi,previous_token=np.array(prev),previous_ready=np.array((D/f'{prev}.npz').exists()))
  meta.append(w)
  if n%100==0:print('DENSE_CUES',n+1,flush=True)
 dump(G/'dense_cache.json',dict(rows=meta,frames=len(entries),scope='Spatially preserved frozen block3/12 features; history backward Farneback flow, signed It≈Ix*backwardFlowX+Iy*backwardFlowY. Future moving ROI from GT projected amodal boxes <30m and speed>.5m/s, diagnostic only.',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 print('DENSE_CACHE_DONE',len(meta),flush=True)
if __name__=='__main__':run()
