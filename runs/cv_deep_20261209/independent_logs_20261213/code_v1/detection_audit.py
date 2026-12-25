"""Actual pretrained COCO detection and scorer sensitivity to detected evidence.
Projected amodal GT-box agreement is NOT detection mAP. Sparse inter-observation
association using predicted boxes is NOT a dense video MOT benchmark.
"""
from common import *
from PIL import Image
from torchvision.models.detection import fasterrcnn_resnet50_fpn,FasterRCNN_ResNet50_FPN_Weights
from torchvision.ops import box_iou
from build_bank import load_model,image_input,corridor_weights
from scipy.optimize import linear_sum_assignment
import torch.nn.functional as F
CAMS=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];CLASS={1:'pedestrian',2:'bicycle',3:'vehicle',4:'bicycle',6:'vehicle',8:'vehicle'}
@torch.inference_mode()
def run():
 torch.set_num_threads(4);weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT;detector=fasterrcnn_resnet50_fpn(weights=weights).eval().cuda();model=load_model();folder=R/'detections';folder.mkdir(exist_ok=True)
 dump(R/'configs/detector.json',dict(architecture='torchvision fasterrcnn_resnet50_fpn',weights_url=weights.url,threshold=.5,agreement_iou=.5,classes=CLASS,limitation='COCO transfer detector; projected amodal annotation agreement, not visible-2D GT mAP.'))
 for n,e in enumerate(ROWS):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  status('detection_grounding',scene=n,total=len(ROWS));b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");z=np.load(R/'objects'/f"{e['token']}.npz");images=[torch.from_numpy(np.array(Image.open(P/'data/sensor_blobs'/e['images'][c]).convert('RGB').resize((1148,672)))).permute(2,0,1).float().cuda()/255 for c in CAMS]
  pred=detector(images);rows=[];desc={d:[] for d in [3,12]};masks=np.zeros((3,4,12,21),np.float32);image,ks,rts=image_input(e);corridor=corridor_weights(torch.tensor(b['native'],device='cuda'),ks,rts).sum(0).cpu().numpy()>0
  patches={d:b[f'patches_{d}'].reshape(4,12,21,384) for d in desc};agreement=[];gt=z['objects'];tracks=[]
  for cam,p in enumerate(pred):
   choose=(p['scores']>=.5)&torch.tensor([int(x) in CLASS for x in p['labels']],device='cuda',dtype=torch.bool);boxes=p['boxes'][choose].cpu().numpy();labels=p['labels'][choose].cpu().numpy();scores=p['scores'][choose].cpu().numpy();gtcam=np.where(gt[:,1]==cam)[0]
   for j,(box,label,confidence) in enumerate(zip(boxes,labels,scores)):
    x0,y0=np.maximum(np.floor(box[:2]/[1148,672]*[21,12]).astype(int),0);x1,y1=np.minimum(np.ceil(box[2:]/[1148,672]*[21,12]).astype(int),[21,12]);rows.append([cam,*box,label,confidence]);masks[0,cam,y0:y1,x0:x1]=1
    if corridor[cam,y0:y1,x0:x1].any():masks[1,cam,y0:y1,x0:x1]=1
    for d in desc:desc[d].append(patches[d][cam,y0:y1,x0:x1].mean((0,1)) if x1>x0 and y1>y0 else np.zeros(384))
    # Nearest same-class GT is diagnostic and never input to model/scorer.
    same=[k for k in gtcam if str(z['names'][int(gt[k,0])])==CLASS[int(label)]];track='';ov=0.
    if same:
     iou=box_iou(torch.tensor(box[None]),torch.tensor(gt[same,2:6])).numpy()[0];k=int(np.argmax(iou));ov=float(iou[k]);track=str(z['tracks'][int(gt[same[k],0])]) if ov>=.5 else ''
    tracks.append(track);agreement.append(ov)
  rng=np.random.default_rng(n+2026)
  for cam in range(4):
   for row in range(12):masks[2,cam,row]=masks[1,cam,row,rng.permutation(21)]
  tr=torch.tensor(b['trajectories'],device='cuda')[None];et=model.hist_encoding(torch.tensor(b['ego'][-1],device='cuda')[None])[:,None];blur=F.interpolate(F.interpolate(image[0],(42,72),mode='bilinear',align_corners=False),(672,1148),mode='bilinear',align_corners=False)[None];out={}
  for mi,label in enumerate(['all_detected','critical_detected','control']):
   if masks[mi].sum()==0:out[label]=b['baseline'];continue
   mask=F.interpolate(torch.tensor(masks[mi],device='cuda')[:,None],(672,1148),mode='nearest')[None];altered=image*(1-mask)+blur*mask;scene=model.image_backbone(altered,model.scene_embeds.repeat(1,1,1,1));out[label]=model._score_trajectories(tr,scene,et)[0].cpu().numpy()
  np.savez_compressed(target,detections=np.asarray(rows).reshape(-1,7),masks=masks,tracks=np.array(tracks).astype(str),gt_overlap=np.array(agreement),clean=b['baseline'],**{f'roi_{d}':np.asarray(v,dtype='float16').reshape(-1,384) for d,v in desc.items()},**out)
  print('DETECTION',n+1,e['token'],len(rows),'agreement',round(float(np.mean(np.asarray(agreement)>=.5)),3) if rows else None,flush=True)
 records=[]
 for e in ROWS:
  future=sorted([g for g in ROWS if g['log']==e['log'] and g['index']>e['index']],key=lambda g:g['index'])
  if not future or future[0]['index']-e['index']>24:continue
  g=future[0];a=np.load(folder/f"{e['token']}.npz");b=np.load(folder/f"{g['token']}.npz");aa=a['detections'];bb=b['detections']
  for cam in range(4):
   ia=np.where(aa[:,0]==cam)[0];ib=np.where(bb[:,0]==cam)[0]
   if len(ia)==0 or len(ib)==0:continue
   iou=box_iou(torch.tensor(aa[ia,1:5]),torch.tensor(bb[ib,1:5])).numpy()
   for mode in ['iou','feature_3','feature_12']:
    if mode=='iou':cost=1-iou
    else:
     d=int(mode.split('_')[1]);fa=F.normalize(torch.tensor(a[f'roi_{d}'][ia].astype('float32')),dim=-1);fb=F.normalize(torch.tensor(b[f'roi_{d}'][ib].astype('float32')),dim=-1);cost=.75*(1-(fa@fb.T).numpy())+.25*(1-iou)
    ca=np.array([CLASS[int(k)] for k in aa[ia,5]]);cb=np.array([CLASS[int(k)] for k in bb[ib,5]]);cost=cost+2*(ca[:,None]!=cb[None,:]);rr,cc=linear_sum_assignment(cost)
    for r,c in zip(rr,cc):
     if cost[r,c]>1:continue
     ta,tb=a['tracks'][ia[r]],b['tracks'][ib[c]];verified=bool(ta and tb)
     records.append(dict(token=e['token'],next_token=g['token'],log=e['log'],split=e['split'],camera=cam,mode=mode,cost=float(cost[r,c]),verified=verified,correct=bool(ta==tb) if verified else None))
 dump(R/'metrics/detection_association.json',records)
if __name__=='__main__':run()
