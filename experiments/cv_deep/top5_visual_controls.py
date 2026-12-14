"""Distinguish brightness shifts, texture and edge-specific effects at discovered ROIs."""
from top5_visual_features import *


def main():
    OUT.mkdir(exist_ok=True);folder=OUT/'cv_controls';folder.mkdir(exist_ok=True)
    protocol=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),controls=['mean-preserving Gaussian3 in each ROI','bilateral filter d15 sigmaColor.1 sigmaSpace3','blur highest25percent Sobel pixels in ROI','blur lowest25percent Sobel pixels in ROI'],scope='Uses same discovered top5, no oracle. Edge masks equal-cardinality before3px inward feather, energy not necessarily equal; record pixel RMS. Mean-preserving blur corrected before clipping; report weighted-sum residual after clipping.')
    dump(OUT/'cv_controls_protocol.json',protocol)
    while not (OUT/'DONE.json').exists():time.sleep(5)
    torch.set_num_threads(4);model=load_model().eval().requires_grad_(False);mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None];captured={};hook=model.scorer.register_forward_hook(lambda m,a,x:captured.update(x[0]))
    for si,(root,e) in enumerate(cohort()):
        dest=folder/f"{e['token']}.npz"
        if dest.exists():continue
        z=np.load(OUT/'scenes'/f"{e['token']}.npz");regions=json.loads(str(z['regions']));b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None]
        with torch.inference_mode():
            rgb=(image*std+mean).clamp(0,1);blur=gaussian(rgb,3);et=model.hist_encoding(ego)[:,None];h,w=rgb.shape[-2:];bilateral=[];sobel=[]
            for cam in range(4):
                im=rgb[0,cam].permute(1,2,0).cpu().numpy();bilateral.append(cv2.bilateralFilter(im,15,.1,3));gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1);sobel.append(np.hypot(gx,gy))
            bilateral=torch.tensor(np.stack(bilateral),device='cuda').permute(0,3,1,2)[None];scores=[];logits=[];metadata=[]
            for fi,ri in enumerate(z['high']):
                r=regions[int(ri)];mask=mask_for(r,h,w);mu=(mask*(blur-rgb)).sum((-1,-2),keepdim=True)/mask.sum((-1,-2),keepdim=True).clamp_min(1);deltas={'mean_preserving':mask*(blur-rgb-mu),'bilateral':mask*(bilateral-rgb)};cam,x,y=r['camera'],r['x'],r['y'];magnitude=sobel[cam][y:y+56,x:x+56];order=np.argsort(magnitude.reshape(-1),kind='stable');count=56*56//4
                for kind,sel in [('edge_high25',order[-count:]),('edge_low25',order[:count])]:
                    sparse=torch.zeros_like(mask);roi=torch.zeros(56*56,device='cuda');roi[torch.tensor(sel.copy(),device='cuda')]=1;sparse[0,cam,0,y:y+56,x:x+56]=roi.reshape(56,56);deltas[kind]=mask*sparse*(blur-rgb)
                for kind,delta in deltas.items():
                    changed=(rgb+delta).clamp(0,1);edit=image+(changed-rgb)/std;memory=model.image_backbone(edit,model.scene_embeds.repeat(1,1,1,1));s=model._score_trajectories(tr,memory,et)[0];scores.append(s.cpu().numpy());logits.append(np.stack([captured[k][0].cpu().numpy() for k in KEYS],-1));metadata.append(dict(feature=fi+1,kind=kind,pixel_rms=float((changed-rgb).square().mean().sqrt()),roi_weighted_sum_shift=((changed-rgb)*mask).sum((-1,-2)).cpu().numpy().tolist()))
        with dest.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,scores=np.array(scores),logits=np.array(logits),metadata=np.array(json.dumps(metadata)))
        dest.with_suffix('.partial').replace(dest);print('TOP5_CV_CONTROLS',si+1,len(cohort()),e['token'],flush=True)
    hook.remove();dump(OUT/'CV_CONTROLS_DONE.json',dict(scenes=len(cohort())))

if __name__=='__main__':main()
