"""Detector-seeded 1.5-second KLT visual tracking with forward/backward checks.
Ground-truth tracks only score outcomes. No GT is used to propagate tracks.
Control: hold the current detector box fixed in past frames. Not HOTA/IDF1/MOT.
"""
from common import *
import cv2,pickle
from PIL import Image
from object_audit import project
from report import estimate
CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
def iou(a,b):
 lo=np.maximum(a[:2],b[:2]);hi=np.minimum(a[2:],b[2:]);inter=np.maximum(hi-lo,0).prod();return float(inter/max(np.maximum(a[2:]-a[:2],0).prod()+np.maximum(b[2:]-b[:2],0).prod()-inter,1e-8))
def load_frames(frames,e):
 images=[];gt=[]
 for idx in range(e['index']-3,e['index']+1):
  f=frames[idx];gray=[];ks=[];rts=[]
  for c in CAMS:
   im=Image.open(P/'data/sensor_blobs'/f['cams'][c]['data_path']).convert('L');w,h=im.size;gray.append(np.asarray(im.resize((574,336))).copy());cam=f['cams'][c];k=np.asarray(cam['cam_intrinsic']).copy();k[0]*=1148/w;k[1]*=672/h;rt=np.eye(4);rt[:3,:3]=cam['sensor2lidar_rotation'];rt[:3,3]=cam['sensor2lidar_translation'];ks.append(k);rts.append(np.linalg.inv(rt))
  boxes={}
  for box,token in zip(f['anns']['gt_boxes'],f['anns']['track_tokens']):
   if not str(token):continue
   for cam,lo,hi in project(np.asarray(box),np.stack(ks),np.stack(rts)):boxes[(str(token),cam)]=np.r_[lo,hi]/2
  images.append(gray);gt.append(boxes)
 return images,gt

def run():
 cv2.setNumThreads(1);torch.set_num_threads(1);folder=R/'klt_tracking';folder.mkdir(exist_ok=True);logs={};deadline=float(os.environ['CV_DEADLINE'])-1200
 for scene,e in enumerate(ROWS):
  target=folder/f"{e['token']}.json"
  if target.exists():continue
  if time.time()>deadline:break
  if e['log'] not in logs:logs[e['log']]=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'))
  images,truth=load_frames(logs[e['log']],e);d=np.load(R/'detections'/f"{e['token']}.npz");records=[]
  for cam in range(4):
   rows=np.where(d['detections'][:,0]==cam)[0];rows=sorted(rows,key=lambda j:-d['detections'][j,6])[:20]
   for j in rows:
    detection=d['detections'][j];initial=detection[1:5]/2;box=initial.copy();mask=np.zeros((336,574),np.uint8);lo=np.maximum(np.floor(box[:2]).astype(int),0);hi=np.minimum(np.ceil(box[2:]).astype(int),[574,336]);mask[lo[1]:hi[1],lo[0]:hi[0]]=255;points=cv2.goodFeaturesToTrack(images[3][cam],maxCorners=50,qualityLevel=.01,minDistance=3,mask=mask);token=str(d['tracks'][j]);alive=points is not None and len(points)>=4;count=0 if points is None else len(points)
    for step in range(1,4):
     retained=0.;inliers=0;kind='lost';fbmedian=None
     if alive:
      past=3-step;current=past+1;q,status,_=cv2.calcOpticalFlowPyrLK(images[current][cam],images[past][cam],points,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));back,bs,_=cv2.calcOpticalFlowPyrLK(images[past][cam],images[current][cam],q,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01));fb=np.linalg.norm((back-points).reshape(-1,2),axis=-1);v=status.ravel().astype(bool)&bs.ravel().astype(bool)&(fb<=1.5)&(q[:,0,0]>=0)&(q[:,0,0]<574)&(q[:,0,1]>=0)&(q[:,0,1]<336);retained=float(v.mean());fbmedian=float(np.median(fb[v])) if v.any() else None;p=points[v,0];q=q[v,0];alive=len(q)>=4
      if alive:
       transform,valid=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.)
       if transform is not None and valid is not None and int(valid.sum())>=4 and .7<np.linalg.norm(transform[0,:2])<1.4:
        corners=np.array([[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]]]);corners=np.c_[corners,np.ones(4)]@transform.T;box=np.r_[corners.min(0),corners.max(0)];points=q[valid.ravel().astype(bool),None,:].astype('float32');inliers=int(valid.sum());kind='ransac_similarity'
       else:
        shift=np.median(q-p,axis=0);box=box+np.tile(shift,2);points=q[:,None,:].astype('float32');inliers=len(q);kind='median_translation'
       alive=len(points)>=4 and np.all(box[2:]>box[:2])
     gt=truth[3-step].get((token,cam)) if token else None;row=dict(token=e['token'],log=e['log'],split=e['split'],camera=cam,detection_index=int(j),class_id=int(detection[5]),confidence=float(detection[6]),step=step,history_seconds=step*.5,initial_area_px=float(np.prod(initial[2:]-initial[:2])*4),initial_points=count,valid=bool(alive),retained_fraction=retained,inliers=inliers,fb_median_px=fbmedian,update=kind,gt_matched=gt is not None,box=(box*2).tolist())
     if gt is not None:row.update(iou=float(iou(box,gt)) if alive else 0.,hold_box_iou=iou(initial,gt),center_error_px=float(np.linalg.norm((box[:2]+box[2:]-gt[:2]-gt[2:])/2)*2) if alive else None)
     records.append(row)
  dump(target,dict(records=records));print('KLT_TRACKING',scene+1,e['token'],len(records),flush=True)
 records=[x for p in folder.glob('*.json') for x in json.loads(p.read_text())['records']];summary={}
 for split in ['train','val','test']:
  for step in [1,2,3]:
   rows=[x for x in records if x['split']==split and x['step']==step];tokens=sorted({x['token'] for x in rows});per=[]
   for token in tokens:
    take=[x for x in rows if x['token']==token];scored=[x for x in take if x['gt_matched']];v=dict(token=token,log=take[0]['log'],valid_fraction=float(np.mean([x['valid'] for x in take])),gt_matched=len(scored))
    if scored:v.update(iou=float(np.mean([x['iou'] for x in scored])),delta_iou_vs_hold=float(np.mean([x['iou']-x['hold_box_iou'] for x in scored])),iou_ge_05=float(np.mean([x['iou']>=.5 for x in scored])))
    per.append(v)
   summary[f'{split}/step_{step}']={k:estimate([x[k] for x in per if k in x],[x['log'] for x in per if k in x]) for k in ['valid_fraction','iou','delta_iou_vs_hold','iou_ge_05']}
 dump(R/'metrics/klt_tracking_summary.json',dict(summary=summary,records=records,scope='Current COCO detector seed boxes, max20/camera, 4 history frames 0.5s apart. KLT forward/backward 1.5px at half image size, RANSAC similarity/median translation fallback. GT track associations used only for evaluation; failures count IoU=0. GT amodal boxes and detector-seed matching bias; not dense MOT metrics.'))
 print('KLT_TRACKING_COMPLETE',len(records),flush=True)
if __name__=='__main__':run()
