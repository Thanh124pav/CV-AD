"""Fine image-space feature discovery and exact five-feature factorial intervention."""
from decision_confidence_interventions import cohort,gaussian,KEYS
from common import *
from build_bank import load_model,image_input
import torch.nn.functional as F
import cv2,hashlib,fcntl,argparse
OUT=R/'top5_visual_features_20261211';SIDE=56

def diverse_ids(trajectories,scores,k=8):
    chosen=[]
    for i in np.argsort(scores)[::-1]:
        if not chosen or min(np.linalg.norm(trajectories[i,:,:2]-trajectories[j,:,:2],axis=-1).mean() for j in chosen)>=.5:chosen.append(int(i))
        if len(chosen)==k:break
    return np.array(chosen,dtype=np.int64)

def candidates(maps,rgb,token):
    # Geometry matched windows on a28px stride, selected by several objectives,
    # Canny structure, coverage and random exploration, no oracle inputs.
    pos=[(c,r*28,col*28) for c in range(4) for r in range(23) for col in range(40)]
    selected=[];sources={}
    def add(i,label):
        if i not in sources:selected.append(i);sources[i]=[]
        sources[i].append(label)
    for label,m in maps.items():
        order=np.argsort(m.reshape(-1))[::-1];local=[]
        for i in order:
            c,y,x=pos[int(i)]
            if all(c!=pos[j][0] or np.hypot(y-pos[j][1],x-pos[j][2])>=56 for j in local):local.append(int(i));add(int(i),label)
            if len(local)==16:break
    edge=[]
    for cam in range(4):
        gray=cv2.cvtColor((rgb[0,cam].permute(1,2,0).cpu().numpy()*255).astype(np.uint8),cv2.COLOR_RGB2GRAY);e=cv2.Canny(gray,80,160).astype('float32')/255;edge.append(e)
    pooled=F.avg_pool2d(torch.tensor(np.stack(edge))[:,None],56,28)[:,0].numpy();local=[]
    for i in np.argsort(pooled.reshape(-1))[::-1]:
        c,y,x=pos[int(i)]
        if all(c!=pos[j][0] or np.hypot(y-pos[j][1],x-pos[j][2])>=56 for j in local):local.append(int(i));add(int(i),'canny')
        if len(local)==8:break
    for c in range(4):
        for rr in [5,17]:
            for cc in [5,20,34]:add(c*23*40+rr*40+cc,'coverage')
    rng=np.random.default_rng(int(hashlib.sha256(token.encode()).hexdigest()[:8],16))
    for i in rng.choice(len(pos),24,replace=False):add(int(i),'random')
    return [dict(camera=pos[i][0],y=pos[i][1],x=pos[i][2],side=56,sources=sources[i]) for i in selected],pooled

def mask_for(region,h,w,side=None):
    side=side or region['side'];offset=(region['side']-side)//2;x0=region['x']+offset;y0=region['y']+offset
    # Feather lies inside the window; disjoint windows never alter same pixel.
    xx=torch.arange(side,device='cuda');f=torch.minimum((xx+1)/3,(side-xx)/3).clamp(0,1);m=torch.zeros((1,4,1,h,w),device='cuda');m[0,region['camera'],0,y0:y0+side,x0:x0+side]=f[:,None]*f[None];return m

def main(limit=0):
    OUT.mkdir(exist_ok=True);(OUT/'scenes').mkdir(exist_ok=True);lock=open(OUT/'worker.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    entries=cohort();entries=entries[:limit] if limit else entries
    protocol=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),scenes=[dict(root=str(root) if root else None,**e) for root,e in entries],feature='56x56 pixel local window (4x4 ViT14 tokens), 3px inward feather. This is a local image feature region, not a verified semantic object.56x56 area is41x smaller than old2x3 camera region.',search='Gradient objectives: clean-winner vs geometrically-diverse runner; top-diverse mean weighted log risk; quality composite. Pool abs(gradient*(RGB-Gaussian3)) into56windows/28stride.16 candidates/objective;8Canny;24coverage;24random. Gradient only proposes candidates; actual CV interventions define rank.',discovery='Each shortlisted window blur and sharpen at +/-0.5 sigma3. Potential = RMS centered score change on fixed up-to8 clean high-score trajectories separated ADE>=0.5m. Normalize by max(clean diverse score std,1e-3). Also record absolute score units.',selection='Top5 actual potential subject to no overlapping rectangular supports; low5 and random5 controls. Top5 are among searched candidates, not exhaustive globally optimal pixel set. No oracle for selection.',dose='Single-feature visibility +/-0.25,+/-1 sigma3; +/-0.5 sigma7;28x28centered-window +/-0.5 sigma3. Discovery +/-0.5 not independent validation.',factorial='All32 subsets of top5 at blur0.5 and1.0; also random5 subsets blur0.5. Empty input and all preserved pixels exactly original. Disjoint support ensures pixel edits additive.',correlation='Per-scene Pearson of centered score-effect vectors across fullfixedbank, plus diverse shortlist; label feature rankF1..F5 is within-scene not shared semantic identity. Exact Shapley margin/head attribution and pair interaction from32 subsets; score/head nonadditivity before sigmoid also measured.',fixed='Frozen model, current images, fixed trajectories and ego; oracle read only later for retrospective analysis.26 reused independent logs, not fresh sealed holdout.')
    if not (OUT/'protocol.json').exists():dump(OUT/'protocol.json',protocol)
    torch.set_num_threads(4);torch.manual_seed(111);model=load_model().eval().requires_grad_(False);mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None];captured={};hook=model.scorer.register_forward_hook(lambda m,a,x:captured.update(x[0]))
    for si,(root,e) in enumerate(entries):
        target=OUT/'scenes'/f"{e['token']}.npz"
        if target.exists():continue
        tic=time.time();b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None]
        with torch.no_grad():et=model.hist_encoding(ego)[:,None];rgb=(image*std+mean).clamp(0,1);blurs={s:gaussian(rgb,s) for s in [3,7]}
        def forward(im):
            memory=model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1));score=model._score_trajectories(tr,memory,et)[0];co=torch.stack([captured[k][0] for k in KEYS],-1);return score,co
        with torch.no_grad():clean,cleanlogit=forward(image);clean=clean.cpu().numpy();cleanlogit=cleanlogit.cpu().numpy()
        assert float(abs(clean-b['baseline']).max())<2e-4
        ids=diverse_ids(b['trajectories'],clean);assert len(ids)>=2;scale=max(float(clean[ids].std()),1e-3)
        # Multi-objective gradients suggest, never certify, decision-making regions.
        leaf=image.detach().requires_grad_(True);s,co=forward(leaf);risk=(-F.softplus(-co[:,:3])*torch.tensor([10,13,6],device='cuda')).sum(-1);quality=torch.log(co[:,3:].sigmoid()@torch.tensor([14.,15.,2.],device='cuda'));objs={'margin':s[int(ids[0])]-s[int(ids[1])],'risk':risk[ids].mean(),'quality':quality[ids].mean()};maps={}
        for oi,(name,obj) in enumerate(objs.items()):
            grad=torch.autograd.grad(obj,leaf,retain_graph=oi<2)[0];sal=(grad*(rgb-blurs[3])/std).abs().sum(2)[0];maps[name]=F.avg_pool2d(sal[:,None],56,28)[:,0].detach().cpu().numpy()
        del s,co,risk,quality,objs,grad,leaf,captured
        captured={};regions,edges=candidates(maps,rgb,e['token']);h,w=rgb.shape[-2:];scores=[clean];logits=[cleanlogit];metadata=[dict(name='clean',features=[],amounts=[],sigma=0,side=0,pixel_rms=0.)];cache={}
        with torch.inference_mode():
            def evaluate(name,rs,amounts,sigma=3,side=None):
                delta=torch.zeros((1,4,1,h,w),device='cuda')
                for r,a in zip(rs,amounts):delta+=a*mask_for(regions[int(r)],h,w,side)
                raw=rgb+delta*(rgb-blurs[sigma]);changed=raw.clamp(0,1);edited=image+(changed-rgb)/std;s,co=forward(edited);idx=len(scores);scores.append(s.cpu().numpy());logits.append(co.cpu().numpy());metadata.append(dict(name=name,features=list(map(int,rs)),amounts=amounts,sigma=sigma,side=side or 56,pixel_rms=float((changed-rgb).square().mean().sqrt())))
                if len(rs)==1:cache[(int(rs[0]),amounts[0],sigma,side or 56)]=idx
                return idx
            noop=evaluate('noop',[],[]);assert np.array_equal(scores[noop],clean)
            potential=[]
            for ri,r in enumerate(regions):
                vals=[]
                for amount in [-.5,.5]:
                    j=evaluate(f'discovery_{ri}_{amount}',[ri],[amount]);d=(scores[j][ids]-clean[ids]);vals.append(float(np.sqrt(np.mean((d-d.mean())**2))/scale))
                potential.append(float(np.mean(vals)))
            def pick(order):
                chosen=[]
                for ri in order:
                    r=regions[int(ri)]
                    if all(r['camera']!=regions[j]['camera'] or abs(r['x']-regions[j]['x'])>=56 or abs(r['y']-regions[j]['y'])>=56 for j in chosen):chosen.append(int(ri))
                    if len(chosen)==5:return chosen
                raise RuntimeError('not enough disjoint candidate windows')
            high=pick(np.argsort(potential,kind='stable')[::-1]);low=pick(np.argsort(potential,kind='stable'));rng=np.random.default_rng(29);random=pick(rng.permutation(len(regions)))
            for role,chosen in [('high',high),('low',low),('random',random)]:
                for fi,ri in enumerate(chosen):
                    for amount in [-1.,-.25,.25,1.]:evaluate(f'dose_{role}_F{fi+1}_{amount}',[ri],[amount])
                    if role=='high':
                        for amount in [-.5,.5]:evaluate(f'sigma7_F{fi+1}_{amount}',[ri],[amount],7)
                        for amount in [-.5,.5]:evaluate(f'scale28_F{fi+1}_{amount}',[ri],[amount],3,28)
            for role,chosen,strengths in [('high',high,[.5,1.]),('random',random,[.5])]:
                for strength in strengths:
                    for bits in range(32):
                        active=[chosen[k] for k in range(5) if bits>>k&1]
                        if bits==0:j=0
                        elif len(active)==1:j=cache[(active[0],-strength,3,56)]
                        else:j=evaluate(f'subset_{role}_{strength}_{bits}',active,[-strength]*len(active))
                        cache[(role,strength,bits)]=j
            subset_index=np.array([[cache[('high',strength,bits)] for bits in range(32)] for strength in [.5,1.]])
            random_index=np.array([cache[('random',.5,bits)] for bits in range(32)])
        with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,scores=np.array(scores),logits=np.array(logits),metadata=np.array(json.dumps(metadata)),regions=np.array(json.dumps(regions)),potential=np.array(potential),high=np.array(high),low=np.array(low),random=np.array(random),diverse_ids=ids,normalization=np.array(scale),subset_index=subset_index,random_subset_index=random_index,gradient_margin=maps['margin'],gradient_risk=maps['risk'],gradient_quality=maps['quality'],canny_density=edges,trajectory_sha256=np.array(hashlib.sha256(b['trajectories'].tobytes()).hexdigest()),baseline_error=np.array(float(abs(clean-b['baseline']).max())))
        target.with_suffix('.partial').replace(target);dump(OUT/'status.json',dict(scene=si+1,total=len(entries),token=e['token'],candidates=len(regions),evaluations=len(scores),seconds=time.time()-tic));print('TOP5_SCENE',si+1,len(entries),e['token'],len(regions),len(scores),round(time.time()-tic,1),flush=True)
    hook.remove();dump(OUT/'DONE.json',dict(scenes=len(entries)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=0);main(p.parse_args().limit)
