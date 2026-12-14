"""Signed risk responses, dose transfer, image/region semantics, factorial figures."""
from decision_confidence_interventions import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def run():
    result=json.loads((OUT/'RESULTS.json').read_text());details=[];semantics=[];factorials=[];lookup={e['token']:(root,e) for root,e in cohort()};out=OUT/'figures';out.mkdir(exist_ok=True)
    for scene in result['scenes']:
        token=scene['token'];root,e=lookup[token];z=np.load(OUT/'scenes'/f'{token}.npz');s=z['scores'];logit=z['logits'];p=np.exp(-np.logaddexp(0,-logit));m=json.loads(str(z['metadata']));top=z['top'];keep=z['keep'];y=z['oracle'];c=z['oracle_components'];b,_,_,_=labels(e,root);oracle_index={int(i):j for j,i in enumerate(keep)};selected=json.loads(str(z['selected']));detpath=R/'detections'/f'{token}.npz';dets=np.load(detpath)['detections'] if detpath.exists() else []
        for role,patch in selected.items():
            cam,row,col=np.unravel_index(patch,(4,2,3));boxes=[]
            for det in dets:
                if int(det[0])!=cam:continue
                x0,y0,x1,y1=det[1:5];area=max(0,min(x1,(col+1)*1148/3)-max(x0,col*1148/3))*max(0,min(y1,(row+1)*672/2)-max(y0,row*672/2));fraction=area/max((x1-x0)*(y1-y0),1)
                if fraction>.2:boxes.append(dict(class_id=int(det[5]),confidence=float(det[6]),box_fraction=float(fraction)))
            semantics.append(dict(token=token,log=e['log'],role=role,camera=['front','back','left','right'][cam],row=int(row),column=int(col),geometry_proxy=float(z['geometry'][patch]),detector_cache_available=detpath.exists(),overlapping_detections=boxes))
        for j,meta in enumerate(m):
            if not meta['name'].startswith(('dose_','scale7_','global_')):continue
            changed=int(s[j].argmax());base=int(s[0].argmax());gt_delta=float(y[oracle_index[changed]]-y[oracle_index[base]]) if changed in oracle_index and base in oracle_index else None
            ade=float(np.linalg.norm(b['trajectories'][changed,:,:2]-b['trajectories'][base,:,:2],axis=-1).mean());fde=float(np.linalg.norm(b['trajectories'][changed,-1,:2]-b['trajectories'][base,-1,:2]));d=dict(token=token,log=e['log'],name=meta['name'],winner_changed=changed!=base,winner_ADE_m=ade,winner_FDE_m=fde,winner_ADE_ge_0_5m=ade>=.5,winner_FDE_ge_1m=fde>=1.,winner_oracle_delta=gt_delta,winner_oracle_available=gt_delta is not None,**{k+'_signed_change':float((p[j,top,i]-p[0,top,i]).mean()) for i,k in enumerate(['NOC','DAC','DDC'])})
            valid=np.prod(c[:,:4],axis=1)==1
            for name,i in [('NOC',0),('DAC',1)]:
                for category,mask in [('valid',valid),('invalid',c[:,i]==0)]:d[f'{name}_{category}_signed_change']=float((p[j,keep[mask],i]-p[0,keep[mask],i]).mean()) if mask.any() else None
            details.append(d)
        for rec in result['interactions']:
            if rec['token']!=token:continue
            pair=json.loads(str(z['pairs']))[rec['kind']];find=lambda patches,amounts:next(j for j,x in enumerate(m) if x['patches']==patches and x['amounts']==amounts and x['sigma']==3)
            j=find(pair,[rec['a'],rec['b']]);u=find([pair[0]],[rec['a']]);v=find([pair[1]],[rec['b']]);di=logit[j]-logit[u]-logit[v]+logit[0]
            factorials.append(dict(**rec,**{k+'_logit_nonadditivity':float(abs(di[top,i]).mean()) for i,k in enumerate(['NOC','DAC','DDC'])}))
    summaries={};contrasts={};rng=np.random.default_rng(113)
    for name in sorted({d['name'] for d in details}):
        take=[r for r in details if r['name']==name];summaries[name]={k:float(np.mean([r[k] for r in take if r.get(k) is not None])) for k in take[0] if k not in ['token','log','name'] and any(r.get(k) is not None for r in take)}
        originals={r['token']:r for r in result['per_intervention'] if r['name']=='clean'};current=[r for r in result['per_intervention'] if r['name']==name]
        for metric in ['quality','regret','NOC_squared_error','DAC_squared_error']:
            diff=np.array([r[metric]-originals[r['token']][metric] for r in current if np.isfinite(r[metric]) and np.isfinite(originals[r['token']][metric])]);boot=diff[rng.integers(len(diff),size=(4000,len(diff)))].mean(1) if len(diff) else np.array([np.nan]);contrasts[name+'/'+metric]=dict(delta=float(diff.mean()) if len(diff) else None,ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(diff))
    # Publish representative and extreme outcomes with selection disclosed.
    strength={sc['token']:max(sc['potential']) for sc in result['scenes']};chosen=sorted(strength,key=strength.get,reverse=True)[:2]+sorted(strength,key=strength.get)[:1]
    # Dose curves: same discovered location, unseen strengths, equal scene weights.
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for role,color in [('high','#c53c31'),('random','#797979'),('low','#246aa6')]:
        doses=[-1.,-.25,0.,.25,1.]
        for ax,metric,label in zip(axes,['decision_response','DAC_change','top1_flip'],['Decision margin response / clean std','Mean |DAC probability change|','Fraction switching trajectory']):
            vals=[]
            for a in doses:vals.append(0 if a==0 else result['groups'][f'dose_{role}_{a}'][metric])
            ax.plot(doses,vals,'o-',color=color,label=role);ax.set(xlabel='Blur (-) / sharpen (+) strength',ylabel=label);ax.grid(alpha=.2);ax.legend()
    fig.suptitle(f'{result["n_scenes"]} independent-log scenes; regions selected at +/-0.5, curves at unseen strengths');fig.tight_layout();fig.savefig(out/'dose_response.png',dpi=170);plt.close(fig)
    for token in chosen:
        root,e=lookup[token];z=np.load(OUT/'scenes'/f'{token}.npz');m=json.loads(str(z['metadata']));selected=json.loads(str(z['selected']));fig,axes=plt.subplots(2,4,figsize=(16,7));camnames=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];potential=z['potential'].reshape(4,2,3);vmax=potential.max()
        for cam,name in enumerate(camnames):
            im=Image.open(P/'data/sensor_blobs'/e['images'][name]).convert('RGB');axes[0,cam].imshow(im);axes[0,cam].set_title(name);axes[0,cam].axis('off');w,h=im.size
            axes[0,cam].imshow(potential[cam],extent=[0,w,h,0],alpha=.45,cmap='magma',vmin=0,vmax=vmax,interpolation='nearest')
            for role,patch in selected.items():
                c,r,col=np.unravel_index(patch,(4,2,3))
                if c==cam:axes[0,cam].text((col+.5)*w/3,(r+.5)*h/2,role,color='cyan',ha='center',fontsize=11)
            for i,k in enumerate(['NOC','DAC','DDC']):
                vals=[];doses=[-1.,-.5,-.25,0.,.25,.5,1.]
                for a in doses:
                    j=0 if a==0 else next(j for j,x in enumerate(m) if x['patches']==[selected['high']] and x['amounts']==[a] and x['sigma']==3)
                    pp=np.exp(-np.logaddexp(0,-z['logits'][j]));vals.append(pp[z['top'][0],i])
                if cam<3 and cam==i:axes[1,cam].plot(doses,vals,'o-');axes[1,cam].set(title=f'{k}: original winner',xlabel='Blur (-) / sharpen (+)',ylabel='Predicted probability');axes[1,cam].grid(alpha=.2)
        axes[1,3].plot(z['scores'][0,z['top']],'o-',label='clean')
        for a in [-1.,1.]:
            j=next(j for j,x in enumerate(m) if x['name']==f'dose_high_{a}');axes[1,3].plot(z['scores'][j,z['top']],'o-',label=f'high {a:+}')
        axes[1,3].set(title='Scores of fixed clean top8',xlabel='Clean rank',ylabel='Score');axes[1,3].legend();fig.suptitle(token+' | selection: top2 / bottom1 maximum decision potential');fig.tight_layout();fig.savefig(out/f'{token}.png',dpi=150);plt.close(fig)
    dump(OUT/'DEEP_ANALYSIS.json',dict(signed_head_responses=summaries,paired_vs_clean=contrasts,per_intervention=details,region_semantics=semantics,interactions=factorials,case_selection=chosen,scope='Pre-existing logs, one scene/log. Head error contrasts are exploratory across multiple doses. Detector overlap and geometric corridor are descriptive proxies, not semantic ground truth. Original winner oracle comparison only where both candidates already labelled.'))
    text=['# Diễn giải confidence và tương tác vùng ảnh',f'{result["n_scenes"]} cảnh / {result["n_logs"]} log; {result["forward_evaluations"]} lần đánh giá ảnh × full trajectory bank.', '', 'Các vùng được chọn dựa trên thay đổi margin điểm, không dùng ground truth. Sự nhạy với can thiệp không tự chứng minh model hiểu đúng vùng ảnh.','', '![Dose response](figures/dose_response.png)', '', '## Thay đổi confidence có hướng','Can thiệp | ΔNOC (pp) | ΔDAC (pp) | ΔDDC (pp) | đổi top1 % | ΔGT winner ×100 (nếu có nhãn)','---|---:|---:|---:|---:|---:']
    for name,v in summaries.items():
        text.append(f'{name} | {100*v["NOC_signed_change"]:.3f} | {100*v["DAC_signed_change"]:.3f} | {100*v["DDC_signed_change"]:.3f} | {100*v["winner_changed"]:.1f} | {100*v.get("winner_oracle_delta",float("nan")):.2f}')
    text+=['', 'Đổi index top1 có thể chỉ là đổi giữa hai trajectory gần như trùng nhau. DEEP_ANALYSIS.json báo thêm ADE/FDE lựa chọn cũ-mới và tỷ lệ ADE≥0.5m, FDE≥1m; không diễn giải mọi lần đổi index là đổi hành vi lớn.', '', 'GT winner chỉ tính khi cả lựa chọn cũ và mới đã có nhãn; không đồng nhất với toàn bộ số lần đổi lựa chọn. ΔGT là điểm trên ảnh gốc: blur/sharpen không thay đổi thế giới thực.', '', '## Tương tác', 'Chi tiết từng cặp trong DEEP_ANALYSIS.json gồm tác động A một mình và A khi B thay đổi, đảo dấu margin, và nonadditivity cả logits lẫn xác suất. Nonadditivity ở logits giúp kiểm tra hiệu ứng không chỉ đến từ sigmoid.', '', '## Các trường hợp minh họa']
    for token in chosen:text += ['',f'![{token}](figures/{token}.png)']
    (OUT/'DEEP_REPORT.md').write_text('\n'.join(text)+'\n');print('DEEP_ANALYSIS_DONE',flush=True)

if __name__=='__main__':run()
