"""Keep critical patterns unchanged; suppress background and vary inter-pattern blur."""
from decision_confidence_interventions import cohort,gaussian,KEYS
from late_layer_followup import labels,measure,paired
from common import *
from build_bank import load_model,image_input
import torch.nn.functional as F
import fcntl,hashlib
OUT=R/'relative_blur_20261211';PRIOR=R/'decision_confidence_interventions_20261211'

def entries():
    first=cohort();seen={e['token'] for root,e in first};rest=[]
    for name in ['fresh','fresh_expanded']:
        root=R/name
        rest += [(root,e) for e in json.loads((root/'data/manifest.json').read_text())['scenes'] if e['token'] not in seen]
    return first+rest

def configs():
    out={}
    for sigma in [3,7]:
        for bg in [.25,.5,1.]:
            for k in [1,2,4]:
                for kind in ['high','low','random']:out[f'keep_{kind}_k{k}_s{sigma}_b{bg}']=dict(kind='keep',mask=kind,k=k,sigma=sigma,bg=bg)
            out[f'global_s{sigma}_b{bg}']=dict(kind='global',sigma=sigma,bg=bg)
            for a in [0.,.25,.5,1.]:
                for b in [0.,.25,.5,1.]:out[f'pair_s{sigma}_bg{bg}_a{a}_b{b}']=dict(kind='pair',sigma=sigma,bg=bg,a=a,b=b)
    return out

def refs(name):
    if name=='clean':return []
    c=configs()[name];sigma=c['sigma'];bg=c['bg'];out=['clean',f'global_s{sigma}_b{bg}']
    if c['kind']=='keep':out += [f'keep_low_k{c["k"]}_s{sigma}_b{bg}',f'keep_random_k{c["k"]}_s{sigma}_b{bg}']
    else:out += [f'pair_s{sigma}_bg{bg}_a{c["b"]}_b{c["a"]}',f'keep_high_k2_s{sigma}_b{bg}']
    return list(dict.fromkeys(out))

def select():
    rows=[]
    for root,e in entries():
        if root is not None:continue
        z=np.load(OUT/'scenes'/f"{e['token']}.npz");b,keep,y,c=labels(e,root)
        for name in ['clean']+list(configs()):rows.append(dict(token=e['token'],log=e['log'],split='development',method=name,**measure(z['scores'][list(z['names']).index(name)],z['scores'][0],b,keep,y,c)))
    groups={name:{m:float(np.nanmean([r[m] for r in rows if r['method']==name])) for m in ['quality','native','regret']} for name in ['clean']+list(configs())};base=groups['clean'];chosen={}
    for family in ['keep','pair']:
        candidates=[]
        for name,cfg in configs().items():
            if cfg['kind']!=family or (family=='keep' and cfg['mask']!='high') or (family=='pair' and cfg['a']==cfg['b']):continue
            v=groups[name]
            if v['regret']<=base['regret'] and v['native']>=base['native']-.01 and v['quality']>base['quality']:candidates.append(name)
        chosen[family]=max(candidates,key=lambda n:(groups[n]['quality'],-groups[n]['regret'])) if candidates else 'clean'
    dump(OUT/'selection.json',dict(selected=chosen,development_logs=12,criterion='Separate keep-high/pair-asymmetric: max quality subject to nonworse regret and native accuracy loss <=1pp; require positive quality gain else clean. No confirmation data for selection.',development=groups,selection_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    return chosen

def main():
    OUT.mkdir(exist_ok=True);(OUT/'scenes').mkdir(exist_ok=True);lock=open(OUT/'worker.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    first=cohort();allrows=entries();cfg=configs();dump(OUT/'protocol.json',dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),configs=cfg,development=[e['token'] for root,e in first if root is None],confirmation_logs=sorted({e['log'] for root,e in allrows if root is not None}),selection='12 development logs only. Selected arms fixed before confirmation oracle analysis. All103 scenes14 other logs; no new sealed logs.',importance='Reuse +/-0.5 sigma3 image sensitivity from previous26 diagnostic scenes. For remaining89 calculate same24-region scan without oracle. Full trajectories and ego fixed.',image_edit='Original normalized image + blur_gate*(Gaussian(RGB)-RGB)/STD. No sharp enhancement. Gate0 preserves original pixels exactly. Region interiors preserved; 8px inward border feather blends into background.',arms='Preserve top1/2/4 high/low/random regions, blur remainder at .25/.5/1 sigma3/7. Separate top2 critical patterns A/B factorial blur0/.25/.5/1; background blur.25/.5/1. Asymmetric patterns are a separate selection family.',controls='Original; global blur; equal-area keep-low/keep-random; swapped A/B blur; preserve both. No-op uses actual zero blur-gate; exact score equality required.',candidate_set='Original per-scene full bank context; evaluation only existing oracle labels; reused labels for retrospective analysis only.'))
    torch.set_num_threads(4);torch.manual_seed(917);model=load_model().eval().requires_grad_(False);mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None];captured={};hook=model.scorer.register_forward_hook(lambda m,a,x:captured.update(x[0]));chosen=None;firsttokens={e['token'] for root,e in first}
    for si,(root,e) in enumerate(allrows):
        if si==len(first) and chosen is None:chosen=json.loads((OUT/'selection.json').read_text())['selected'] if (OUT/'selection.json').exists() else select()
        target=OUT/'scenes'/f"{e['token']}.npz"
        if target.exists():continue
        b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];ego=torch.tensor(b['ego'][-1],device='cuda')[None];tic=time.time()
        with torch.inference_mode():
            et=model.hist_encoding(ego)[:,None];rgb=(image*std+mean).clamp(0,1);blurred={s:gaussian(rgb,s) for s in [3,7]};h,w=rgb.shape[-2:]
            def score(im):
                memory=model.image_backbone(im,model.scene_embeds.repeat(1,1,1,1));s=model._score_trajectories(tr,memory,et)[0];co=torch.stack([captured[k][0] for k in KEYS],-1);return s.cpu().numpy(),co.cpu().numpy()
            clean,cleancomp=score(image);assert float(abs(clean-b['baseline']).max())<2e-4
            noop,_=score(image+torch.zeros_like(image));assert np.array_equal(noop,clean)
            prior=PRIOR/'scenes'/f"{e['token']}.npz"
            if prior.exists():potential=np.load(prior)['potential']
            else:
                top=np.argsort(clean)[-8:][::-1].copy();den=max(float(clean[top].std()),1e-5);potential=[]
                for p in range(24):
                    small=torch.zeros((4,1,2,3),device='cuda');cam,row,col=np.unravel_index(p,(4,2,3));small[cam,0,row,col]=1;mask=F.interpolate(small,(h,w),mode='bilinear',align_corners=False)[None];values=[]
                    for a in [-.5,.5]:
                        edit=(rgb+a*mask*(rgb-blurred[3])).clamp(0,1);s,_=score((edit-mean)/std);values.append(float(abs((s[top]-s[top[0]])-(clean[top]-clean[top[0]])).mean()/den))
                    potential.append(float(np.mean(values)))
                potential=np.array(potential)
            order=np.argsort(potential,kind='stable')[::-1];low=np.argsort(potential,kind='stable');rng=np.random.default_rng(int(hashlib.sha256(e['token'].encode()).hexdigest()[:8],16));random=rng.permutation(24);masks=[]
            for p in range(24):
                cam,row,col=np.unravel_index(p,(4,2,3));x0=int(col*w/3);x1=int((col+1)*w/3);y0=int(row*h/2);y1=int((row+1)*h/2);xx=torch.arange(x1-x0,device='cuda');yy=torch.arange(y1-y0,device='cuda');gx=torch.minimum((xx+1)/8,(x1-x0-xx)/8).clamp(0,1);gy=torch.minimum((yy+1)/8,(y1-y0-yy)/8).clamp(0,1);mask=torch.zeros((1,4,1,h,w),device='cuda');mask[0,cam,0,y0:y1,x0:x1]=gy[:,None]*gx[None];masks.append(mask)
            wanted=set(cfg) if e['token'] in firsttokens else set(n for name in chosen.values() for n in [name,*refs(name)] if n!='clean')
            names=['clean'];scores=[clean];components=[cleancomp];energies=[0.];preserve_errors=[0.]
            for name in cfg:
                if name not in wanted:continue
                v=cfg[name];bg=v['bg'];gate=torch.full_like(masks[0],bg);protected=torch.zeros_like(gate,dtype=torch.bool)
                if v['kind']=='keep':
                    ids={'high':order,'low':low,'random':random}[v['mask']][:v['k']];union=sum((masks[int(p)] for p in ids),torch.zeros_like(gate));assert float(union.max())<=1;gate*=1-union;protected=union==1
                elif v['kind']=='pair':
                    ma,mb=masks[int(order[0])],masks[int(order[1])];assert float((ma*mb).max())==0;gate+=(v['a']-bg)*ma+(v['b']-bg)*mb
                    if v['a']==0:protected |= ma==1
                    if v['b']==0:protected |= mb==1
                assert float(gate.min())>=-1e-6 and float(gate.max())<=1+1e-6;gate=gate.clamp(0,1);edit=image+gate*(blurred[v['sigma']]-rgb)/std;err=float((edit-image).abs().masked_select(protected.expand_as(image)).max()) if protected.any() else 0.;assert err==0
                s,co=score(edit);names.append(name);scores.append(s);components.append(co);energies.append(float((gate*(blurred[v['sigma']]-rgb)).square().mean().sqrt()));preserve_errors.append(err)
        with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,names=np.array(names),scores=np.array(scores),logits=np.array(components),potential=potential,pixel_rms=np.array(energies),preserved_region_error=np.array(preserve_errors),noop_error=np.array(float(abs(noop-clean).max())),trajectory_sha256=np.array(hashlib.sha256(b['trajectories'].tobytes()).hexdigest()))
        target.with_suffix('.partial').replace(target);dump(OUT/'status.json',dict(scene=si+1,total=len(allrows),token=e['token'],methods=len(names),seconds=time.time()-tic));print('RELATIVE_BLUR',si+1,len(allrows),e['token'],len(names),round(time.time()-tic,1),flush=True)
        if si+1==len(first):chosen=select()
    hook.remove();dump(OUT/'DONE.json',dict(scenes=len(allrows)));report()

def report():
    selection=json.loads((OUT/'selection.json').read_text());chosen=selection['selected'];needed={'clean'}
    for name in chosen.values():needed.update([name,*refs(name)])
    records=[]
    for root,e in entries():
        path=OUT/'scenes'/f"{e['token']}.npz"
        if not path.exists():continue
        z=np.load(path);b,keep,y,c=labels(e,root);split='development' if root is None else 'confirmation';names=z['names'].tolist()
        for name in names:
            if name not in needed:continue
            i=names.index(name);p=np.exp(-np.logaddexp(0,-z['logits'][i]));row=dict(token=e['token'],log=e['log'],split=split,method=name,NOC_squared_error=float(((p[keep,0]-c[:,0])**2).mean()),DAC_squared_error=float(((p[keep,1]-c[:,1])**2).mean()),**measure(z['scores'][i],z['scores'][0],b,keep,y,c));records.append(row)
    metrics=['quality','ooc','native','regret','zero','NOC_squared_error','DAC_squared_error'];groups={}
    for split in ['development','confirmation']:
        for name in needed:
            rows=[r for r in records if r['split']==split and r['method']==name]
            if rows:groups[split+'/'+name]=dict(scenes=len(rows),logs=len({r['log'] for r in rows}),**{m:float(np.nanmean([r[m] for r in rows])) for m in metrics})
    contrasts={}
    for name in chosen.values():
        if name=='clean':continue
        for ref in refs(name):contrasts[name+'_vs_'+ref]=paired(records,name,ref,'confirmation')
    dump(OUT/'RESULTS.json',dict(selection=selection,summary=groups,paired_confirmation=contrasts,per_scene=records))
    lines=['# Giữ nguyên pattern quan trọng, làm mờ tín hiệu cạnh tranh','', '12 log phát triển chọn cấu hình; 103 cảnh từ14 log khác đánh giá cấu hình cố định. Đây là log đã được dùng trong các nghiên cứu trước, không phải holdout mới. Tập trajectory, ego và trọng số giữ nguyên. Vùng được giữ có pixel nội thất nguyên vẹn; biên8px feather. Không sharpen ảnh.', '', 'Method | split | scenes/logs | quality % | OOC % | native % | regret ×100 | DAC MSE','---|---|---|---:|---:|---:|---:|---:']
    for key,v in groups.items():
        split,name=key.split('/',1);lines.append(f'{name} | {split} | {v["scenes"]}/{v["logs"]} | {100*v["quality"]:.2f} | {100*v["ooc"]:.2f} | {100*v["native"]:.2f} | {100*v["regret"]:.2f} | {v["DAC_squared_error"]:.5f}')
    lines += ['', '## Cấu hình chọn trên development',json.dumps(chosen,indent=2),'', '## Chênh lệch confirmation và CI95% bootstrap theo log',json.dumps(contrasts,indent=2),'', 'Tăng độ nhạy, tăng confidence hay đổi top1 chưa tự là gain. Đọc quality accuracy và regret so baseline/đối chứng. Không điều chỉnh cấu hình sau khi đọc confirmation. Pixel vùng giữ nguyên và no-op phải có sai số đúng0. Các tương tác và best-case theo cảnh không được dùng để chọn cấu hình triển khai.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('RELATIVE_BLUR_REPORT',len(records),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--report',action='store_true');args=p.parse_args();report() if args.report else main()
