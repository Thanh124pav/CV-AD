"""Finer disjoint supports and detected-object interventions after coarse scan."""
from decision_confidence_interventions import *

def run():
    folder=OUT/'fine';folder.mkdir(exist_ok=True);torch.set_num_threads(4);model=load_model().eval().requires_grad_(False)
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None];capture={};hook=model.scorer.register_forward_hook(lambda m,a,x:capture.update(x[0]));summary=[]
    for si,(root,e) in enumerate(cohort()):
        dest=folder/f"{e['token']}.npz"
        if dest.exists():continue
        z=np.load(OUT/'scenes'/f"{e['token']}.npz");high=json.loads(str(z['selected']))['high'];cam,row,col=np.unravel_index(high,(4,2,3));b,keep,y,c=labels(e,root);image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None];top=z['top'];den=max(float(z['scores'][0,top].std()),1e-5)
        with torch.inference_mode():
            et=model.hist_encoding(ego)[:,None];rgb=(image*std+mean).clamp(0,1);blur=gaussian(rgb,3);h,w=rgb.shape[-2:];masks=[];regions=[]
            def rect(camera,x0,y0,x1,y1):
                x0=max(0,int(x0));x1=min(w,int(x1));y0=max(0,int(y0));y1=min(h,int(y1));mask=torch.zeros((1,4,1,h,w),device='cuda')
                if x1<=x0 or y1<=y0:return mask
                xx=torch.arange(x1-x0,device='cuda');yy=torch.arange(y1-y0,device='cuda');feather=8
                gx=torch.minimum((xx+1)/feather,(x1-x0-xx)/feather).clamp(0,1);gy=torch.minimum((yy+1)/feather,(y1-y0-yy)/feather).clamp(0,1);mask[0,camera,0,y0:y1,x0:x1]=gy[:,None]*gx[None];return mask
            for a in range(2):
                for d in range(2):
                    box=[(col+d/2)*w/3,(row+a/2)*h/2,(col+(d+1)/2)*w/3,(row+(a+1)/2)*h/2];masks.append(rect(cam,*box));regions.append(dict(kind='fine_grid',camera=int(cam),box=box))
            detection=R/'detections'/f"{e['token']}.npz"
            if detection.exists():
                ds=np.load(detection)['detections'];ranking=[]
                for i,det in enumerate(ds):
                    if int(det[0])!=cam:continue
                    x0,y0,x1,y1=det[1:5];inter=max(0,min(x1,(col+1)*w/3)-max(x0,col*w/3))*max(0,min(y1,(row+1)*h/2)-max(y0,row*h/2))
                    if inter>0:ranking.append((inter*float(det[6]),i))
                for _,i in sorted(ranking,reverse=True)[:2]:
                    det=ds[i];masks.append(rect(int(det[0]),*det[1:5]));regions.append(dict(kind='detected_object',camera=int(det[0]),box=det[1:5].tolist(),class_id=int(det[5]),detector_confidence=float(det[6])))
            scores=[];logits=[];meta=[];imgs={}
            def evaluate(name,ids,amounts):
                gate=sum((masks[i]*a for i,a in zip(ids,amounts)),torch.zeros_like(masks[0]));raw=rgb+gate*(rgb-blur);edit=raw.clamp(0,1);memory=model.image_backbone((edit-mean)/std,model.scene_embeds.repeat(1,1,1,1));s=model._score_trajectories(tr,memory,et)[0].cpu().numpy();j=len(scores);scores.append(s);logits.append(np.stack([capture[k][0].cpu().numpy() for k in KEYS],-1));meta.append(dict(name=name,regions=ids,amounts=amounts,pixel_rms=float((edit-rgb).square().mean().sqrt())));return j
            base=evaluate('clean',[],[]);assert float(abs(scores[base]-z['scores'][0]).max())<2e-4
            potential=[];singles={}
            for i in range(len(regions)):
                values=[]
                for a in [-.5,.5]:
                    j=evaluate(f'region_{i}_{a}',[i],[a]);singles[i,a]=j;values.append(float(abs((scores[j][top]-scores[j][top[0]])-(scores[0][top]-scores[0][top[0]])).mean()/den))
                potential.append(float(np.mean(values)))
            first,second=map(int,np.argsort(potential[:4])[-2:][::-1]);pixel_additivity=[]
            assert float((masks[first]*masks[second]).max())==0
            for a in [-.5,.5]:
                for d in [-.5,.5]:
                    j=evaluate(f'pair_{a}_{d}',[first,second],[a,d]);u=singles[first,a];v=singles[second,d];syn=scores[j]-scores[u]-scores[v]+scores[0];pair=(rgb+(a*masks[first]+d*masks[second])*(rgb-blur)).clamp(0,1);onlya=(rgb+a*masks[first]*(rgb-blur)).clamp(0,1);onlyb=(rgb+d*masks[second]*(rgb-blur)).clamp(0,1);pixelerr=float((pair-onlya-onlyb+rgb).abs().max());pixel_additivity.append(pixelerr);summary.append(dict(token=e['token'],log=e['log'],a=a,b=d,score_margin_nonadditivity=float(abs(syn[top]-syn[top[0]]).mean()/den),pixel_nonadditivity_max=pixelerr))
            for a in [-1.,1.]:evaluate(f'fine_high_dose_{a}',[first],[a])
        with dest.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,scores=np.array(scores),logits=np.array(logits),metadata=np.array(json.dumps(meta)),regions=np.array(json.dumps(regions)),potential=np.array(potential),pair=np.array([first,second]),pixel_additivity_error=np.array(pixel_additivity))
        dest.with_suffix('.partial').replace(dest);print('FINE_SCENE',si+1,e['token'],len(scores),flush=True)
    hook.remove();dump(OUT/'FINE_DONE.json',dict(scenes=len(list(folder.glob('*.npz')))))

if __name__=='__main__':run()
