"""Training-free matched visual edits, frozen scorer on fixed shared bank."""
import json,pickle,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from build_bank import P,R,D,load_model,image_input,corridor_weights
R=P/'runs/toad_visual_grounding_20261209_0143_v2'

@torch.inference_mode()
def main():
    model=load_model();rows=json.loads((D/'manifest.json').read_text())['scenes']
    done=0
    while done<len(rows):
        pending=[e for e in rows if not (R/'metrics'/f"{e['token']}_visual.npz").exists()]
        if not pending: break
        made=False
        for e in pending:
            token=e['token'];path=R/'candidate_bank'/f'{token}.npz'
            if not path.exists(): continue
            t=time.monotonic();bank=np.load(path);img,ks,rts=image_input(e)
            tr=torch.from_numpy(bank['trajectories'])[None].cuda();ego=torch.from_numpy(bank['ego'])[None].cuda()
            # Choose corridor from frozen native proposals without inspecting oracle labels.
            w=corridor_weights(torch.from_numpy(bank['native']).cuda(),ks,rts).sum(0)
            critical=torch.zeros_like(w)
            for c in range(4):
                k=min(int((w[c]>0).sum()),25) # <=10% camera patch grid
                if k: critical[c].flatten()[w[c].flatten().topk(k).indices]=1
            shifted=torch.roll(critical,10,-1)
            rng=torch.Generator(device='cuda').manual_seed(2)
            random=critical.clone()
            for c in range(4):
                for row in range(12): random[c,row]=critical[c,row,torch.randperm(21,generator=rng,device='cuda')]
            masks={k:F.interpolate(v[:,None],size=(672,1148),mode='nearest')[None] for k,v in [('critical',critical),('shifted',shifted),('random',random)]}
            blurry=F.interpolate(F.interpolate(img[0],size=(42,72),mode='bilinear',align_corners=False),size=(672,1148),mode='bilinear',align_corners=False)[None]
            # Bounded unsharp residual, strength predeclared at 0.5.
            sharp=(img+.5*(img-blurry)).clamp(-3,3)
            et=model.hist_encoding(ego[:,-1])[:,None]
            output={'critical_mask':critical.cpu().numpy(),'shifted_mask':shifted.cpu().numpy(),'random_mask':random.cpu().numpy()}
            for label,mask in masks.items():
                for op,edited in [('blur',blurry),('sharpen',sharp)]:
                    altered=img*(1-mask)+edited*mask
                    scene=model.image_backbone(altered,model.scene_embeds.repeat(1,1,1,1))
                    output[f'{label}_{op}']=model._score_trajectories(tr,scene,et)[0].cpu().numpy()
            scene=model.image_backbone(sharp,model.scene_embeds.repeat(1,1,1,1))
            output['uniform_sharpen']=model._score_trajectories(tr,scene,et)[0].cpu().numpy()
            # Region-wise raw RGB targets for information accessibility probe.
            output['rgb_target']=F.adaptive_avg_pool2d(img[0],(12,21)).flatten(2).transpose(1,2).cpu().numpy()
            # Current object center occupancy probe uses annotations only for diagnosis.
            frames=pickle.load(open(D/'logs'/f"{e['log']}.pkl",'rb')); frame=frames[e['index']]
            boxes=np.asarray(frame['anns']['gt_boxes']);points=np.concatenate([boxes[:,:3],np.ones((len(boxes),1))],-1)
            occ=np.zeros((4,12,21),dtype='float32')
            for c in range(4):
                cp=points@rts[c].T;uv=cp[:,:3]@ks[c].T;uv=uv[:,:2]/np.maximum(uv[:,2:],1e-6)
                valid=(cp[:,2]>.25)&(uv[:,0]>=0)&(uv[:,0]<1148)&(uv[:,1]>=0)&(uv[:,1]<672)
                xy=(uv[valid]/np.array([1148,672])*np.array([21,12])).astype(int)
                occ[c,xy[:,1],xy[:,0]]=1
            output['object_center_target']=occ
            np.savez_compressed(R/'metrics'/f'{token}_visual.npz',**output)
            done+=1;made=True
            print('VISUAL',done,token,'secs',round(time.monotonic()-t,2),'mask_cells',int(critical.sum()),flush=True)
        if not made: time.sleep(10)
    print('VISUAL COMPLETE',done,flush=True)
if __name__=='__main__': main()
