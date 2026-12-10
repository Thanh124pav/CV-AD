"""Actual logged futures: signed Eulerian It and signed Sobel Ix,Iy.
Only current/history camera features and known planned ego poses are model inputs.
"""
from common import *
from build_bank import load_model,image_input
import pickle,cv2
from PIL import Image
G=R/'intensity_gradient';CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def luminance(path):
 rgb=np.asarray(Image.open(path).convert('RGB').resize((84,48)),dtype=np.float32)/255
 return rgb@[.299,.587,.114]
def spatial(im):
 return np.stack([cv2.resize(cv2.Sobel(im,cv2.CV_32F,1,0,ksize=3,scale=1/8),(21,12),interpolation=cv2.INTER_AREA),cv2.resize(cv2.Sobel(im,cv2.CV_32F,0,1,ksize=3,scale=1/8),(21,12),interpolation=cv2.INTER_AREA)])
@torch.inference_mode()
def run(phase):
 torch.set_num_threads(2);cv2.setNumThreads(1);folder=G/'cache';folder.mkdir(exist_ok=True);phase_folder=G/f'cache_{phase}';phase_folder.mkdir(exist_ok=True);windows=json.loads((G/'windows.json').read_text());anchors={e['token']:e for e in ROWS};logs={};model=None;image_cache={};counts={s:np.zeros(8,int) for s in ['train','val','test']};rows=[]
 for wi,w in enumerate(windows):
  token=w['token'];target=folder/f'{token}.npz'
  if w['log'] not in logs:logs[w['log']]=pickle.load(open(P/'data/logs'/f"{w['log']}.pkl",'rb'))
  frames=logs[w['log']];i=w['index'];e=anchors[w['anchor']];b=np.load(OLD/'candidate_bank'/f"{w['anchor']}.npz");hist=np.load(R/'temporal/cache'/f"{w['anchor']}.npz")['memory'].astype('float32');oi=w['offset']+3
  def read(j,c):
   name=frames[j]['cams'][c]['data_path'];path=P/'data/sensor_blobs'/name
   if not path.exists():return None
   if name not in image_cache:image_cache[name]=luminance(path).astype('float32')
   return image_cache[name]
  images=[read(i,c) for c in CAMS];assert all(x is not None for x in images)
  previous_images=[read(i-1,c) for c in CAMS];previous_valid=all(x is not None for x in previous_images)
  current=np.stack([spatial(x) for x in images]);target_grads=np.zeros((8,4,3,12,21),np.float32);valid=np.zeros((8,4,3),bool);horizons=[]
  transform=np.linalg.inv(frames[i]['lidar2global']);poses=[]
  for h in range(1,9):
   future=transform@frames[i+h]['lidar2global'];poses.append([future[0,3],future[1,3],np.arctan2(future[1,0],future[0,0])]);dt=(frames[i+h]['timestamp']-frames[i+h-1]['timestamp'])/1e6;horizons.append((frames[i+h]['timestamp']-frames[i]['timestamp'])/1e6);assert .1<dt<1.5
   for c,cam in enumerate(CAMS):
    new=read(i+h,cam)
    if new is None:continue
    target_grads[h-1,c,1:]=spatial(new);valid[h-1,c,1:]=True;old=read(i+h-1,cam)
    if old is not None:target_grads[h-1,c,0]=cv2.resize((new-old)/dt,(21,12),interpolation=cv2.INTER_AREA);valid[h-1,c,0]=True
  past=np.zeros((4,3,12,21),np.float32);past[:,1:]=current
  if previous_valid:
   dt=(frames[i]['timestamp']-frames[i-1]['timestamp'])/1e6
   for c in range(4):past[c,0]=cv2.resize((images[c]-previous_images[c])/dt,(21,12),interpolation=cv2.INTER_AREA)
  if target.exists():
   saved=np.load(target);base={k:saved[k] for k in ['current_feature','previous_feature','query_feature','ego','previous_feature_valid']}
  else:
   if model is None:model=load_model()
   memory=torch.from_numpy(hist[oi])[None].cuda();previous_feature=hist[max(oi-1,0)].reshape(4,16,256).mean(1);prev_feature_valid=oi>0
   if oi==0 and previous_valid:
    entry={**e,'index':i-1,'images':{c:frames[i-1]['cams'][c]['data_path'] for c in CAMS}};im,_,_=image_input(entry);previous_feature=model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1))[0].reshape(4,16,256).mean(1).cpu().numpy();prev_feature_valid=True
   tr=np.asarray(poses,dtype=np.float32);bank=b['trajectories'].copy();shift=transform@frames[e['index']]['lidar2global'];bank[...,:2]=bank[...,:2]@shift[:2,:2].T+shift[:2,3];bank[...,2]+=np.arctan2(shift[1,0],shift[0,0]);context=torch.from_numpy(np.concatenate([bank,tr[None]],0))[None].cuda();ego=b['ego'][max(0,len(b['ego'])+w['offset']-1)];et=model.hist_encoding(torch.from_numpy(ego)[None].cuda())[:,None];query=(model.scorer_attention(model.pos_embed(context.flatten(-2)),memory)+et)[0,-1].cpu().numpy()
   base=dict(current_feature=hist[oi].reshape(4,16,256).mean(1),previous_feature=previous_feature,query_feature=query,ego=ego,previous_feature_valid=np.array(prev_feature_valid))
  if not bool(base['previous_feature_valid']) and previous_valid:
   if model is None:model=load_model()
   entry={**e,'index':i-1,'images':{c:frames[i-1]['cams'][c]['data_path'] for c in CAMS}};im,_,_=image_input(entry);base['previous_feature']=model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1))[0].reshape(4,16,256).mean(1).cpu().numpy();base['previous_feature_valid']=np.array(True)
  tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**base,trajectory=np.asarray(poses,np.float32),horizons=np.asarray(horizons,np.float32),target=target_grads,valid=valid,current_spatial=current,past_gradient=past,previous_image_valid=np.array(previous_valid))
  tmp.replace(target);snapshot=phase_folder/target.name
  if snapshot.exists():snapshot.unlink()
  os.link(target,snapshot)
  counts[w['split']]+=valid.all((1,2));rows.append(w)
  if wi%40==0:print('GRAD_CACHE',phase,wi+1,len(windows),{s:v.tolist() for s,v in counts.items()},flush=True)
 dump(G/f'cache_{phase}.json',dict(phase=phase,windows=len(rows),valid_all_channels_by_horizon={s:v.tolist() for s,v in counts.items()},definition=dict(It='(I[t+h]-I[t+h-0.5])/actual_dt at fixed camera pixels, normalized luminance/sec',IxIy='signed Sobel on 84x48 luminance, scale1/8, average pooled12x21',not_optical_flow='Eulerian intensity changes include camera ego motion, scene motion and illumination; not world-object velocity'),rows=rows,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 print('GRAD_CACHE_DONE',phase,flush=True)
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'pilot')
