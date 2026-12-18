"""Frozen V3 refiner transfer to disjoint OpenScene logs and map locations.

Recomputes only current/past CV inputs at inference. No oracle or future field is
read until scoring predictions. The V3 checkpoint and strength remain locked.
"""
from common import *
from build_bank import load_model, image_input
from decision_feature_refiner_causal_patch import (OUT, GRID, TrackGraphRefiner, DirectionHead,
    visual_features, rgb_and_blur, mask_edit, score, _unit)
from temporal_cache import flow_pair
from gradient_cache import luminance
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from PIL import Image
import torch.nn.functional as F
import argparse, pickle, cv2, hashlib

CAMS=('CAM_F0','CAM_B0','CAM_L0','CAM_R0')
CLASSES={1,2,3,4,6,8}


def previous_patches(model, entry):
    captured={};handles=[];vit=model.image_backbone.model.lora_vit
    start=model.image_backbone.num_prefix_tokens+vit.num_prefix_tokens
    gh,gw=vit.patch_embed.grid_size
    for depth in [3,12]:
        def tap(module,args,output,depth=depth):
            y=F.layer_norm(output,(output.shape[-1],))[:,start:]
            y=y.reshape(4,gh,gw,384).permute(0,3,1,2)
            captured[depth]=F.adaptive_avg_pool2d(y,GRID).float()
        handles.append(vit.blocks[depth-1].register_forward_hook(tap))
    try:
        image,_,_=image_input(entry)
        with torch.inference_mode():model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1))
    finally:
        for handle in handles:handle.remove()
    return captured[3],captured[12]


def track_maps(detections,gray_current,gray_previous):
    track=np.zeros((4,1,*GRID),np.float32)
    detected=np.zeros_like(track)
    valid_count=0;attempted=0
    for d in detections:
        cam=int(d[0]);x0,y0,x1,y1=d[1:5]
        a=max(0,int(x0/1148*21));b=min(21,int(np.ceil(x1/1148*21)))
        c=max(0,int(y0/672*12));f=min(12,int(np.ceil(y1/672*12)))
        if a<b and c<f:detected[cam,0,c:f,a:b]=np.maximum(detected[cam,0,c:f,a:b],d[6])
    for cam in range(4):
        rows=np.where(detections[:,0]==cam)[0]
        rows=sorted(rows,key=lambda j:-detections[j,6])[:20]
        for j in rows:
            d=detections[j];x0,y0,x1,y1=d[1:5]
            a=max(0,int(x0/1148*21));b=min(21,int(np.ceil(x1/1148*21)))
            c=max(0,int(y0/672*12));f=min(12,int(np.ceil(y1/672*12)))
            if a>=b or c>=f:continue
            initial=d[1:5]/2;lo=np.maximum(np.floor(initial[:2]).astype(int),0)
            hi=np.minimum(np.ceil(initial[2:]).astype(int),[574,336]);mask=np.zeros((336,574),np.uint8)
            mask[lo[1]:hi[1],lo[0]:hi[0]]=255
            points=cv2.goodFeaturesToTrack(gray_current[cam],maxCorners=50,qualityLevel=.01,minDistance=3,mask=mask)
            attempted+=1
            if points is None or len(points)<4:continue
            q,status,_=cv2.calcOpticalFlowPyrLK(gray_current[cam],gray_previous[cam],points,None,
                winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            if q is None:continue
            back,bs,_=cv2.calcOpticalFlowPyrLK(gray_previous[cam],gray_current[cam],q,None,
                winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
            if back is None:continue
            fb=np.linalg.norm((back-points).reshape(-1,2),axis=-1)
            v=status.ravel().astype(bool)&bs.ravel().astype(bool)&(fb<=1.5)&\
              (q[:,0,0]>=0)&(q[:,0,0]<574)&(q[:,0,1]>=0)&(q[:,0,1]<336)
            retained=float(v.mean());p=points[v,0];q=q[v,0]
            if len(q)<4:continue
            estimate,inlier=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.)
            if estimate is not None and inlier is not None and int(inlier.sum())>=4 and \
               .7<np.linalg.norm(estimate[0,:2])<1.4:
                inliers=int(inlier.sum());alive=inliers>=4
            else:
                inliers=len(q);alive=inliers>=4
            if not alive:continue
            valid_count+=1
            reliability=float(d[6])*min(1.,inliers/16)*retained*np.exp(-float(np.median(fb[v]))/3)
            track[cam,0,c:f,a:b]=np.maximum(track[cam,0,c:f,a:b],reliability)
    return torch.from_numpy(detected).cuda(),torch.from_numpy(track).cuda(),valid_count,attempted


def transfer_features(model,detector,entry,frames,bank,rgb):
    i=entry['index'];previous=frames[i-1];current=frames[i]
    dt=(current['timestamp']-previous['timestamp'])/1e6
    assert 0<dt<2,(entry['token'],dt)
    prior={**entry,'index':i-1,'images':{c:previous['cams'][c]['data_path'] for c in CAMS}}
    past3,past12=previous_patches(model,prior)
    current3=torch.from_numpy(bank['patches_3'].reshape(4,12,21,384).astype('float32')).cuda().permute(0,3,1,2)
    current12=torch.from_numpy(bank['patches_12'].reshape(4,12,21,384).astype('float32')).cuda().permute(0,3,1,2)
    raw_current=[];raw_previous=[];motion=[];stats=[];flows=[];intensity=[];gray_current=[];gray_previous=[]
    for cam in CAMS:
        a=P/'data/sensor_blobs'/prior['images'][cam];b=P/'data/sensor_blobs'/entry['images'][cam]
        prior_rgb=np.asarray(Image.open(a).convert('RGB').resize((1148,672)))
        now_rgb=np.asarray(Image.open(b).convert('RGB').resize((1148,672)))
        raw_previous.append(prior_rgb);raw_current.append(now_rgb)
        item,stat=flow_pair(prior_rgb,now_rgb);motion.append(item);stats.append(stat)
        old=luminance(a).astype('float32');now=luminance(b).astype('float32')
        backward=cv2.calcOpticalFlowFarneback((now*255).astype('uint8'),(old*255).astype('uint8'),
            None,.5,3,11,3,5,1.2,0)/dt
        flows.append(cv2.resize(backward,(21,12),interpolation=cv2.INTER_AREA))
        gx=cv2.Sobel(now,cv2.CV_32F,1,0,ksize=3,scale=1/8)
        gy=cv2.Sobel(now,cv2.CV_32F,0,1,ksize=3,scale=1/8)
        intensity.append(cv2.resize(gx*backward[...,0]+gy*backward[...,1],(21,12),interpolation=cv2.INTER_AREA))
        gray_current.append(cv2.resize(cv2.cvtColor(now_rgb,cv2.COLOR_RGB2GRAY),(574,336)))
        gray_previous.append(cv2.resize(cv2.cvtColor(prior_rgb,cv2.COLOR_RGB2GRAY),(574,336)))
    flow=np.stack(flows)
    flow=torch.from_numpy(flow).cuda().float()
    yy,xx=torch.meshgrid(torch.arange(12,device='cuda'),torch.arange(21,device='cuda'),indexing='ij')
    lookup=torch.stack(((xx[None]+flow[...,0]*dt/4)/20*2-1,
                        (yy[None]+flow[...,1]*dt/4)/11*2-1),-1)
    match3=(1+(_unit(current3)*_unit(F.grid_sample(past3,lookup,align_corners=True))).sum(1,keepdim=True))/2
    match12=(1+(_unit(current12)*_unit(F.grid_sample(past12,lookup,align_corners=True))).sum(1,keepdim=True))/2
    imgs=[torch.from_numpy(x.copy()).permute(2,0,1).float().cuda()/255 for x in raw_current]
    with torch.inference_mode():pred=detector(imgs)
    detections=[]
    for cam,p in enumerate(pred):
        take=(p['scores']>=.5)&torch.tensor([int(x) in CLASSES for x in p['labels']],device='cuda',dtype=torch.bool)
        for box,label,confidence in zip(p['boxes'][take].cpu().numpy(),p['labels'][take].cpu().numpy(),p['scores'][take].cpu().numpy()):
            detections.append([cam,*box,label,confidence])
    detections=np.asarray(detections).reshape(-1,7)
    detected,track,valid,attempted=track_maps(detections,gray_current,gray_previous)
    residual=torch.from_numpy(np.stack(motion)[...,2:4]).cuda().permute(0,3,1,2).float()
    affine_valid=[float(item['compensator_valid']) for item in stats]
    affine_valid=torch.tensor(affine_valid,device='cuda')[:,None,None,None]
    temporal=torch.from_numpy(np.stack(intensity)).cuda().float()[:,None]
    raw=torch.cat([residual.clamp(-2,2),temporal.clamp(-2,2),match3,match12,
                   (match12-match3).abs(),detected,track,affine_valid.expand(4,1,*GRID)],1)
    assert raw.shape==(4,9,*GRID) and torch.isfinite(raw).all()
    return visual_features(rgb,raw,current3,current12),dict(detections=len(detections),klt_valid=valid,klt_attempted=attempted,dt=dt)


def run(cohort,limit):
    torch.set_num_threads(4);cv2.setNumThreads(1)
    folder=R/cohort;rows=json.loads((folder/'data/manifest.json').read_text())['scenes'][:limit]
    output=OUT/f'transfer_{cohort}';output.mkdir(parents=True,exist_ok=True)
    base=TrackGraphRefiner().cuda().eval()
    base.load_state_dict(torch.load(OUT/'refiner.pt',map_location='cuda',weights_only=True)['state'])
    head=DirectionHead().cuda().eval()
    head.load_state_dict(torch.load(OUT/'direction_head.pt',map_location='cuda',weights_only=True)['state'])
    policy=json.loads((OUT/'utility_policy.json').read_text())
    assert policy['selected']=='utility_0.15',policy
    strength=float(policy['strength'])
    model=load_model().eval().requires_grad_(False)
    detector=fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).eval().cuda()
    logs={}
    for i,e in enumerate(rows):
        path=output/f"{e['token']}.json"
        if path.exists():continue
        if e['log'] not in logs:logs[e['log']]=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'))
        frames=logs[e['log']];bank=np.load(folder/'common_bank'/f"{e['token']}.npz")
        image,_,_=image_input(e);rgb,blurred=rgb_and_blur(image)
        with torch.inference_mode():
            features,diagnostics=transfer_features(model,detector,e,frames,bank,rgb)
            prediction=head(base,features);value,direction=prediction.max(1)
            flat=value.flatten(1);k=round(flat.shape[1]*.25)
            selected=torch.zeros_like(flat).scatter_(1,flat.topk(k,dim=1).indices,1).reshape(4,*GRID)*(value>0)
            signed=torch.where(direction==0,1.,-1.)*selected*strength
            seed=int.from_bytes(hashlib.sha256(e['token'].encode()).digest()[:8],'little')
            generator=torch.Generator(device='cuda').manual_seed(seed)
            perm=torch.stack([torch.randperm(flat.shape[1],device='cuda',generator=generator) for _ in range(4)])
            shuffled=signed.flatten(1).gather(1,perm).reshape(4,*GRID)
            trajectories=torch.from_numpy(bank['trajectories'])[None].cuda()
            ego=torch.from_numpy(bank['ego'][-1])[None].cuda()
            clean=score(model,image,trajectories,ego).cpu().numpy()
            changed=score(model,mask_edit(rgb,blurred,signed,1),trajectories,ego).cpu().numpy()
            control=score(model,mask_edit(rgb,blurred,shuffled,1),trajectories,ego).cpu().numpy()
        assert np.max(abs(clean-bank['baseline']))<2e-4
        oracle=np.load(folder/'oracle'/f"{e['token']}.npz")
        ids=oracle['labelled_indices'];ok=np.isfinite(oracle['oracle'])
        y=oracle['oracle'][ok];ids=ids[ok];sources=bank['sources'][ids]
        valid=np.prod(oracle['components'][ok,:4],axis=1)==1
        native=np.isin(sources,['native','gtrs_native_top64']);ooc=~native
        result=dict(token=e['token'],log=e['log'],map_location=frames[e['index']]['map_location'],cohort=cohort,
                    labelled=int(len(ids)),**diagnostics,edited_patches=int(selected.sum()),
                    sharpen_patches=int(((direction==0)*selected).sum()),blur_patches=int(((direction==1)*selected).sum()))
        for name,s in [('clean',clean[ids]),('utility',changed[ids]),('shuffled',control[ids])]:
            chosen=int(s.argmax())
            result[name]=dict(quality=pair_accuracy(s[ooc&valid],y[ooc&valid]),
                              native=pair_accuracy(s[native],y[native]),regret=float(y.max()-y[chosen]),
                              zero=float(not valid[chosen]))
        dump(path,result)
        print('TRANSFER_V3',cohort,i+1,len(rows),e['token'],result['map_location'],flush=True)
    records=[json.loads((output/f"{e['token']}.json").read_text()) for e in rows if (output/f"{e['token']}.json").exists()]
    summary={}
    for location in ['all',*sorted({r['map_location'] for r in records})]:
        take=[r for r in records if location=='all' or r['map_location']==location]
        summary[location]=dict(scenes=len(take),logs=len({r['log'] for r in take}),
            **{method:{key:float(np.nanmean([r[method][key] for r in take]))
                       for key in ['quality','native','regret','zero']} for method in ['clean','utility','shuffled']})
    dump(output/'summary.json',dict(cohort=cohort,summary=summary,
        scope='Frozen V3 checkpoint/strength; disjoint navtrain logs, 201 labelled trajectory subset; offline fixed bank only.'))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cohort',choices=['fresh','fresh_expanded'])
    parser.add_argument('--limit',type=int,default=100000);args=parser.parse_args();run(args.cohort,args.limit)
