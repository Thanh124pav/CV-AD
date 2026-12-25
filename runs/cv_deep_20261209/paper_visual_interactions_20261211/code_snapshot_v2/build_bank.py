"""Frozen official DrivoR generator/CEM, shared real-scene candidate bank + taps."""
import argparse, hashlib, json, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
P=Path('/mnt/data/thanhpv/CV-AD'); R=P/'runs/toad_visual_grounding_20261209_0143'; D=P/'data'
sys.path.insert(0,str(P/'TOAD/drivor_cem_portable'))
from navsim.agents.utils import drivor_cem_standalone as dcs, cem_utils as cu
CAMS=('CAM_F0','CAM_B0','CAM_L0','CAM_R0'); DEPTHS=(3,6,9,12)
MEAN=torch.tensor([.485,.456,.406])[:,None,None]; STD=torch.tensor([.229,.224,.225])[:,None,None]
def load_model():
    overrides=dict(dcs.DEFAULT_DRIVOR_OVERRIDES); overrides['use_cem']=False
    model=dcs.load_drivor(overrides=overrides)
    return model

def image_input(e):
    frames=pickle.load(open(D/'logs'/f"{e['log']}.pkl",'rb')); frame=frames[e['index']]
    imgs=[]; ks=[]; rts=[]
    for name in CAMS:
        im=Image.open(D/'sensor_blobs'/e['images'][name]).convert('RGB'); w,h=im.size
        imgs.append((torch.from_numpy(np.asarray(im.resize((1148,672))).copy()).permute(2,0,1).float()/255-MEAN)/STD)
        cam=frame['cams'][name]; k=np.asarray(cam['cam_intrinsic']).copy(); k[0]*=1148/w; k[1]*=672/h
        rt=np.eye(4); rt[:3,:3]=cam['sensor2lidar_rotation']; rt[:3,3]=cam['sensor2lidar_translation']
        ks.append(k); rts.append(np.linalg.inv(rt))
    return torch.stack(imgs)[None].cuda(), np.stack(ks),np.stack(rts)

def corridor_weights(traj, ks, rts):
    """Deployment-only calibration/trajectory projection; equal-row shifted control."""
    n=len(traj); tr=traj.detach().float().cpu().numpy(); xyz=[]
    for z in (0.,.75,1.5):
        for lateral in (-1.,0.,1.):
            x=tr[...,0]-lateral*np.sin(tr[...,2]); y=tr[...,1]+lateral*np.cos(tr[...,2])
            xyz.append(np.stack([x,y,np.full_like(x,z),np.ones_like(x)],axis=-1))
    points=np.concatenate(xyz,axis=1)
    weights=np.zeros((n,4,12,21),dtype='float32')
    for c in range(4):
        cam=points@rts[c].T; uv=cam[...,:3]@ks[c].T; uv=uv[...,:2]/np.maximum(uv[...,2:],1e-6)
        valid=(cam[...,2]>.25)&(uv[...,0]>=0)&(uv[...,0]<1148)&(uv[...,1]>=0)&(uv[...,1]<672)
        ii,jj=np.where(valid)
        xx=np.minimum((uv[ii,jj,0]/1148*21).astype(int),20); yy=np.minimum((uv[ii,jj,1]/672*12).astype(int),11)
        weights[ii,c,yy,xx]=1
    return torch.from_numpy(weights).cuda()

def pooled_features(patches,weights):
    flat=patches.flatten(0,1).float() # (1008,384)
    w=weights.flatten(1); counts=w.sum(-1,keepdim=True)
    local=w@flat/counts.clamp_min(1)
    global_=flat.mean(0)
    local=torch.where(counts>0,local,global_[None])
    random=torch.roll(weights,shifts=10,dims=-1).flatten(1)@flat/counts.clamp_min(1)
    random=torch.where(counts>0,random,global_[None])
    return global_,local,random

def generate(model,img,ego):
    taps={}; handles=[]; vit=model.image_backbone.model.lora_vit
    def hook(depth):
        def fn(m,inp,out):
            # Uniform LayerNorm readout and fixed patch spatial pooling across depths.
            y=F.layer_norm(out,(out.shape[-1],))
            k=16+vit.num_prefix_tokens; gh,gw=vit.patch_embed.grid_size
            patches=y[:,k:].reshape(4,gh,gw,-1).permute(0,3,1,2)
            pooled=F.adaptive_avg_pool2d(patches,(12,21)).flatten(2).transpose(1,2)
            taps[depth]=pooled.detach()
        return fn
    for depth in DEPTHS: handles.append(vit.blocks[depth-1].register_forward_hook(hook(depth)))
    output=model({'image':img,'ego_status':ego})
    for h in handles: h.remove()
    native=output['proposals']; anchor=output['trajectory']; native_scores=output['pdm_score']
    scene=model.image_backbone(img,model.scene_embeds.repeat(1,1,1,1)); et=model.hist_encoding(ego[:,-1])[:,None]
    score=lambda tr:model._score_trajectories(tr,scene,et)
    speed,past_a,past_omega=dcs._boundary_from_ego_status(ego,.5)
    trace=[]; torch.manual_seed(2); torch.cuda.manual_seed_all(2)
    cem,cs,_=cu.cem_optimize(score,native,speed,past_a,past_omega,init_traj=anchor,num_iterations=5,num_samples=64,num_elites=8,trace=trace)
    anchorfull=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,past_a,past_omega,.5).squeeze(1)
    selected=torch.where((cs>anchorfull)[:,None,None],cem,anchor)
    pieces=[native[0]]; sources=['native']*64; generations=[-1]*64
    torch.manual_seed(1702)
    ctrl=cu.proposals_to_controls(native,speed,.5)
    seeds=torch.arange(64,device='cuda')%64
    base=ctrl[:,seeds]
    for scale in (.25,1.):
        noise=torch.randn_like(base)*base.new_tensor([scale,.08*scale])
        perturb,_=cu.bicycle_rollout(cu.clamp_controls(base+noise),speed,.5)
        pieces.append(perturb[0]); sources+=['independent']*64; generations+=[-1]*64
    for t in trace[1:]:
        pieces.append(t['samples_traj'][0].cuda()); sources+=['cem']*64; generations+=[t['iter']]*64
    pieces.extend([cem,selected]); sources+=['cem_mean','toad_selected']; generations+=[5,5]
    bank=torch.cat(pieces)
    _,unique=np.unique(np.round(bank.cpu().numpy(),4).reshape(len(bank),-1),axis=0,return_index=True)
    unique=np.sort(unique); bank=bank[unique]; sources=np.array(sources)[unique]; generations=np.array(generations)[unique]
    # Native proposals kept as first entries unless exact duplicates were removed.
    distance=torch.cdist(bank[...,:2].flatten(1),native[0,...,:2].flatten(1)).min(-1).values # diagnostics below uses mean pose L2
    distance=(bank[:,None,:,:2]-native[0,None,:,:,:2]).norm(dim=-1).mean(-1).min(-1).values
    return bank,sources,generations,distance,taps,score,dict(native=native[0],anchor=anchor[0],toad=selected[0],native_scores=native_scores[0])

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--limit',type=int,default=10000); args=parser.parse_args()
    model=load_model(); rows=json.loads((D/'manifest.json').read_text())['scenes']; count=0
    # Progressively process ready scenes so downloads do not idle GPU.
    while count<min(args.limit,len(rows)):
        unfinished=[e for e in rows if not (R/'candidate_bank'/f"{e['token']}.npz").exists()]
        if not unfinished: break
        made=False
        for e in unfinished:
            token=e['token']; target=R/'candidate_bank'/f'{token}.npz'
            if not (R/'inputs'/f'{token}.json').exists() or not all((D/'sensor_blobs'/x).is_file() for x in e['images'].values()): continue
            t=time.monotonic()
            try:
                img,ks,rts=image_input(e); ego=torch.from_numpy(np.load(R/'inputs'/f'{token}.npz')['ego'])[None].cuda()
                bank,sources,gens,dist,taps,score,extra=generate(model,img,ego)
                weights=corridor_weights(bank,ks,rts)
                out=dict(trajectories=bank.cpu().numpy(),sources=sources,generation=gens,native_distance=dist.cpu().numpy(),
                         baseline=score(bank[None])[0].cpu().numpy(),ego=ego[0].cpu().numpy(),ks=ks,rts=rts,
                         visible_cells=weights.sum((1,2,3)).cpu().numpy())
                # Shared patches support fresh arbitrary trajectory scoring during later unchanged CEM.
                for depth,patches in taps.items():
                    g,l,r=pooled_features(patches,weights)
                    out[f'patches_{depth}']=patches.cpu().half().numpy()
                    out[f'global_{depth}']=g.cpu().half().numpy(); out[f'local_{depth}']=l.cpu().half().numpy();out[f'random_{depth}']=r.cpu().half().numpy()
                for key,val in extra.items(): out[key]=val.cpu().numpy()
                ctrls=cu.proposals_to_controls(bank[None],ego[:,-1,3],.5)[0]
                out['feasible_control_envelope']=((ctrls[...,0].abs()<=6.1)&(ctrls[...,1].abs()<=1.43)).all(-1).cpu().numpy()
                out['candidate_ids']=np.array([hashlib.sha256(np.round(tr,4).tobytes()).hexdigest()[:20] for tr in out['trajectories']])
                temporary=target.with_suffix('.partial')
                with temporary.open('wb') as f: np.savez_compressed(f,**out)
                temporary.replace(target)
                count+=1;made=True
                print('BANK',count,token,e['split'],len(bank),'seconds',round(time.monotonic()-t,2),'VRAM_GB',round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
                if count>=args.limit: break
            except Exception:
                traceback.print_exc(); raise
        if not made:
            print('waiting for scene images/cache',len(unfinished),flush=True);time.sleep(15)
    print('BANK COMPLETE',count,flush=True)
if __name__=='__main__': main()
