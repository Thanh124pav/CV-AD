"""Frozen image-space interventions: decision potential, risk heads, dose and interaction."""
from late_layer_followup import labels, measure
from common import *
from build_bank import load_model, image_input, corridor_weights
import torch.nn.functional as F
import argparse, hashlib, fcntl
OUT=R/'decision_confidence_interventions_20261211'
KEYS=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','time_to_collision_within_bound','ego_progress','comfort']
GRID=(2,3)

def cohort():
    entries=[(None,e) for e in ROWS]
    for name in ['fresh','fresh_expanded']:
        root=R/name
        entries += [(root,e) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
    # One deterministic scene per independent log, no outcome-based filtering.
    groups={}
    for root,e in entries:
        if e['log'] not in groups or e['token']<groups[e['log']][1]['token']:groups[e['log']]=(root,e)
    return [groups[k] for k in sorted(groups)]

def gaussian(rgb,sigma):
    radius=int(np.ceil(3*sigma));x=torch.arange(-radius,radius+1,device=rgb.device,dtype=rgb.dtype)
    g=torch.exp(-.5*(x/sigma)**2);g/=g.sum();x=rgb[0]
    x=F.conv2d(F.pad(x,(radius,radius,0,0),mode='reflect'),g.reshape(1,1,1,-1).expand(3,1,1,-1),groups=3)
    x=F.conv2d(F.pad(x,(0,0,radius,radius),mode='reflect'),g.reshape(1,1,-1,1).expand(3,1,-1,1),groups=3)
    return x[None]

def main(limit=0):
    OUT.mkdir(exist_ok=True);(OUT/'scenes').mkdir(exist_ok=True)
    lock=open(OUT/'worker.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(4);torch.manual_seed(917)
    entries=cohort();entries=entries[:limit] if limit else entries
    protocol=dict(grid=GRID,cameras=['front','back','left','right'],cohort=[dict(root=str(root) if root else None,**e) for root,e in entries],selection='One lexicographically first token per log; no oracle outcomes used.',potential='Mean abs change in top8 clean-score margins relative to clean winner, normalized by clean top8 score std. Mean over +/-0.5 doses at Gaussian sigma3. Top1 flip reported separately.',intervention='RGB + amount * smooth_region_mask * (RGB-Gaussian(RGB,sigma)), clamp to [0,1]. Negative amount blurs, positive sharpens; bilinear masks; fixed image, ego and full trajectory bank.',scan='24 disjoint coarse region identities; each bilinear mask has overlapping soft support. Scan +/-0.5 sigma3.',confirmation='High/low/random region at unseen doses -1,-0.25,+0.25,+1 sigma3 and +/-0.5 sigma7. This tests response stability across doses, NOT independent localization validation.',interaction='2x2 blur/sharp factorial for high and strongest same-camera neighbor, plus high and strongest other-camera region. Difference of differences in scores, head probabilities and clean top1-runnerup margin.',controls='Exact no-op; low-potential and deterministic random equal-geometry regions; global blur/sharp. Record pixel RMS/clipping. No model training or generator changes.',oracle='Only retrospective scoring-quality and NOC/DAC squared-error diagnostics. Never used to choose scenes, masks, doses or partners.',scope='Image sensitivity is operational decision potential, not proof of semantic understanding or physical counterfactual correctness. Pre-existing logs are reused diagnostics, not sealed new holdout.',created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    if not (OUT/'protocol.json').exists():dump(OUT/'protocol.json',protocol)
    model=load_model().eval().requires_grad_(False);mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None]
    captured={};hook=model.scorer.register_forward_hook(lambda m,a,x:captured.update(x[0]))
    for si,(root,e) in enumerate(entries):
        target=OUT/'scenes'/f"{e['token']}.npz"
        if target.exists():continue
        start=time.time();b,keep,y,c=labels(e,root);image,ks,rts=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None]
        with torch.inference_mode():
            et=model.hist_encoding(ego)[:,None];rgb=(image*std+mean).clamp(0,1);blurs={s:gaussian(rgb,s) for s in [3,7]}
            def score(im):
                memory=model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1));s=model._score_trajectories(tr,memory,et)[0]
                logits=torch.stack([captured[k][0] for k in KEYS],-1)
                return s.cpu().numpy(),logits.cpu().numpy()
            base,comp=score(image);err=float(abs(base-b['baseline']).max());assert err<2e-4,err
            top=np.argsort(base)[-8:][::-1].copy();den=max(float(base[top].std()),1e-5)
            maps=[]
            for i in range(24):
                small=torch.zeros((4,1,*GRID),device='cuda');cam,row,col=np.unravel_index(i,(4,*GRID));small[cam,0,row,col]=1
                maps.append(F.interpolate(small,rgb.shape[-2:],mode='bilinear',align_corners=False)[None])
            scores=[base];logits=[comp];meta=[dict(name='clean',patches=[],amounts=[],sigma=0,pixel_rms=0.,clipped_fraction=0.)]
            cache={}
            def evaluate(name,patches,amounts,sigma=3):
                delta=sum((a*maps[p] for p,a in zip(patches,amounts)),torch.zeros_like(maps[0]))
                raw=rgb+delta*(rgb-blurs[sigma]);changed=raw.clamp(0,1)
                s,co=score((changed-mean)/std);idx=len(scores);scores.append(s);logits.append(co);meta.append(dict(name=name,patches=patches,amounts=amounts,sigma=sigma,pixel_rms=float((changed-rgb).square().mean().sqrt()),clipped_fraction=float(((raw<0)|(raw>1)).float().mean())))
                if len(patches)==1:cache[(patches[0],amounts[0],sigma)]=idx
                return idx
            evaluate('noop',[0],[0.]);noop=float(abs(scores[-1]-base).max());assert noop<2e-4,noop
            potential=[]
            for p in range(24):
                ids=[evaluate(f'scan_{p}_{a}',[p],[a]) for a in [-.5,.5]]
                potential.append(float(np.mean([abs((scores[j][top]-scores[j][top[0]])-(base[top]-base[top[0]])).mean()/den for j in ids])))
            order=np.argsort(potential,kind='stable');high=int(order[-1]);low=int(order[0]);rng=np.random.default_rng(int(hashlib.sha256(e['token'].encode()).hexdigest()[:8],16));random=int(rng.choice([p for p in range(24) if p not in [high,low]]));selected=dict(high=high,low=low,random=random)
            for role,p in selected.items():
                for a in [-1.,-.25,.25,1.]:evaluate(f'dose_{role}_{a}',[p],[a])
                for a in [-.5,.5]:evaluate(f'scale7_{role}_{a}',[p],[a],7)
            cam,row,col=np.unravel_index(high,(4,*GRID));neighbors=[p for p in range(24) if p//6==cam and abs(p//3%2-row)+abs(p%3-col)==1];same=max(neighbors,key=lambda p:potential[p]);cross=max([p for p in range(24) if p//6!=cam],key=lambda p:potential[p]);pairs=dict(neighbor=[high,int(same)],cross_camera=[high,int(cross)])
            for role,pair in pairs.items():
                for a in [-.5,.5]:
                    for d in [-.5,.5]:evaluate(f'interaction_{role}_{a}_{d}',pair,[a,d])
            for a in [-.5,.5]:evaluate(f'global_{a}',list(range(24)),[a]*24)
            geometry=corridor_weights(tr[0,torch.tensor(top,device='cuda')],ks,rts).amax(0);geometry=F.adaptive_avg_pool2d(geometry[:,None],GRID)[:,0].cpu().numpy().reshape(-1)
        payload=dict(scores=np.array(scores),logits=np.array(logits),potential=np.array(potential),metadata=np.array(json.dumps(meta)),selected=np.array(json.dumps(selected)),pairs=np.array(json.dumps(pairs)),top=top,keep=keep,oracle=y,oracle_components=c,geometry=geometry,baseline_error=np.array(err),noop_error=np.array(noop),trajectories_sha256=np.array(hashlib.sha256(b['trajectories'].tobytes()).hexdigest()))
        with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**payload)
        target.with_suffix('.partial').replace(target);dump(OUT/'status.json',dict(completed=len(list((OUT/'scenes').glob('*.npz'))),total=len(entries),log=e['log'],token=e['token'],seconds=time.time()-start));print('DECISION_CONFIDENCE',si+1,len(entries),e['token'],round(time.time()-start,1),flush=True)
    hook.remove();dump(OUT/'DONE.json',dict(scenes=len(entries)));report()

def report():
    entries=cohort();rows=[];interactions=[];scenes=[]
    for root,e in entries:
        path=OUT/'scenes'/f"{e['token']}.npz"
        if not path.exists():continue
        z=np.load(path);s=z['scores'];p=np.exp(-np.logaddexp(0,-z['logits']));meta=json.loads(str(z['metadata']));selected=json.loads(str(z['selected']));top=z['top'];keep=z['keep'];y=z['oracle'];c=z['oracle_components'];base=s[0];den=max(float(base[top].std()),1e-5);b,_,_,_=labels(e,root)
        for i,m in enumerate(meta):
            probdelta=abs(p[i,top,:3]-p[0,top,:3]).mean(0);row=dict(token=e['token'],log=e['log'],**m,decision_response=float(abs((s[i,top]-s[i,top[0]])-(base[top]-base[top[0]])).mean()/den),top1_flip=int(s[i].argmax()!=base.argmax()),NOC_change=float(probdelta[0]),DAC_change=float(probdelta[1]),DDC_change=float(probdelta[2]),NOC_squared_error=float(((p[i,keep,0]-c[:,0])**2).mean()),DAC_squared_error=float(((p[i,keep,1]-c[:,1])**2).mean()),**measure(s[i],base,b,keep,y,c));rows.append(row)
        def single(patch,amount):return next(i for i,m in enumerate(meta) if m['patches']==[patch] and m['amounts']==[amount] and m['sigma']==3)
        for kind,pair in json.loads(str(z['pairs'])).items():
            for a in [-.5,.5]:
                for d in [-.5,.5]:
                    j=next(i for i,m in enumerate(meta) if m['name']==f'interaction_{kind}_{a}_{d}');u=single(pair[0],a);v=single(pair[1],d);synergy=s[j]-s[u]-s[v]+base;psyn=p[j]-p[u]-p[v]+p[0];margin=lambda x:x[top[0]]-x[top[1]]
                    first=margin(s[u]-base);conditional=margin(s[j]-s[v]);interactions.append(dict(token=e['token'],log=e['log'],kind=kind,a=a,b=d,score_nonadditivity=float(abs(synergy[top]-synergy[top[0]]).mean()/den),margin_nonadditivity=float(margin(synergy)/den),NOC_nonadditivity=float(abs(psyn[top,0]).mean()),DAC_nonadditivity=float(abs(psyn[top,1]).mean()),DDC_nonadditivity=float(abs(psyn[top,2]).mean()),A_effect_alone=float(first/den),A_effect_given_B=float(conditional/den),A_effect_sign_reversed=bool(first*conditional<0 and abs(first)>1e-5 and abs(conditional)>1e-5)))
        scenes.append(dict(token=e['token'],log=e['log'],potential=z['potential'].tolist(),selected=selected,geometry=z['geometry'].tolist(),baseline_error=float(z['baseline_error']),noop_error=float(z['noop_error'])))
    metrics=['decision_response','top1_flip','NOC_change','DAC_change','DDC_change','NOC_squared_error','DAC_squared_error','quality','ooc','regret','pixel_rms','clipped_fraction'];groups={}
    for name in sorted({r['name'] for r in rows}):
        take=[r for r in rows if r['name']==name];groups[name]={k:float(np.nanmean([r[k] for r in take])) for k in metrics}
    contrasts={};rng=np.random.default_rng(91)
    for a in [-1.,-.25,.25,1.]:
        for control in ['low','random']:
            name=f'dose_high_{a}';ref=f'dose_{control}_{a}';d=np.array([next(r for r in rows if r['token']==e['token'] and r['name']==name)['decision_response']-next(r for r in rows if r['token']==e['token'] and r['name']==ref)['decision_response'] for e in scenes]);boot=d[rng.integers(len(d),size=(4000,len(d)))].mean(1);contrasts[name+'_vs_'+ref]=dict(delta=float(d.mean()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(d))
    ig={}
    for kind in ['neighbor','cross_camera']:
        take=[r for r in interactions if r['kind']==kind];ig[kind]={k:float(np.mean([r[k] for r in take])) for k in ['score_nonadditivity','NOC_nonadditivity','DAC_nonadditivity','DDC_nonadditivity','A_effect_sign_reversed']}
    dump(OUT/'RESULTS.json',dict(n_scenes=len(scenes),n_logs=len({e['log'] for e in scenes}),forward_evaluations=len(rows),groups=groups,paired=contrasts,interaction_summary=ig,scenes=scenes,per_intervention=rows,interactions=interactions))
    lines=['# Confidence thay đổi khi làm mờ/làm sắc vùng ảnh',f'{len(scenes)} cảnh từ {len(scenes)} log độc lập; model và trajectory giữ nguyên. Mỗi camera chia 2×3 vùng, biên mềm. Không dùng oracle để chọn vùng.', 'Potential = thay đổi tương đối khoảng cách điểm giữa top8 trajectory và trajectory đứng đầu. Chọn vùng bằng ±0.5, kiểm tra lại bằng mức khác; đây là độ ổn định theo liều, không phải tập kiểm định localization độc lập.', '', 'Can thiệp | response | đổi top1 % | ΔNOC (pp) | ΔDAC (pp) | ΔDDC (pp) | DAC MSE | quality % | regret ×100','---|---:|---:|---:|---:|---:|---:|---:|---:']
    for name,v in groups.items():
        if name.startswith('scan_') or name.startswith('interaction_'):continue
        lines.append(f'{name} | {v["decision_response"]:.4f} | {v["top1_flip"]*100:.1f} | {v["NOC_change"]*100:.3f} | {v["DAC_change"]*100:.3f} | {v["DDC_change"]*100:.3f} | {v["DAC_squared_error"]:.5f} | {v["quality"]*100:.2f} | {v["regret"]*100:.2f}')
    lines += ['', '## Tương tác',json.dumps(ig,indent=2), '', 'Nonadditivity = f(A,B)−f(A,0)−f(0,B)+f(0,0). Báo trên score margin và xác suất từng head; hiệu ứng trên xác suất có thể gồm phi tuyến sigmoid. Đảo dấu = tác động của A lên margin top1/top2 đổi dấu khi B được can thiệp.', '', 'Vùng nhạy không đồng nghĩa vùng được hiểu đúng. So confidence change với NOC/DAC squared error, chất lượng ranking và regret để tách độ nhạy với hiệu quả. Sharpen chỉ tăng tương phản tần số cao, không tạo thêm chi tiết thật. Kết quả chỉ xác lập ảnh hưởng trong model trên ảnh can thiệp, chưa xác lập nguyên nhân vật lý hoặc tăng chất lượng chạy xe.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',len(scenes),len(rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=0);parser.add_argument('--report',action='store_true');a=parser.parse_args()
    report() if a.report else main(a.limit)
