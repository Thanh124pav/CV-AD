"""Confidence decomposition, per-log confirmation, and original/edited image figures."""
from relative_blur import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

def terms(logits):
    risk=(-np.logaddexp(0,-logits[:,:3])*np.array([10,13,6])).sum(-1)
    q=np.log(np.exp(-np.logaddexp(0,-logits[:,3:]))@np.array([14,15,2]));return risk,q

def bootstrap(rows,metric):
    take=[r for r in rows if r.get(metric) is not None and np.isfinite(r[metric])];logs=sorted({r['log'] for r in take})
    if not logs:return None
    sums=np.array([sum(r[metric] for r in take if r['log']==log) for log in logs]);nums=np.array([sum(r['log']==log for r in take) for log in logs]);draw=np.random.default_rng(613).integers(len(logs),size=(4000,len(logs)));boot=sums[draw].sum(1)/nums[draw].sum(1)
    return dict(mean=float(sums.sum()/nums.sum()),ci95=np.percentile(boot,[2.5,97.5]).tolist(),logs=len(logs),scenes=len(take))

def main():
    report();r=json.loads((OUT/'RESULTS.json').read_text());chosen=r['selection']['selected'];diagnostic=[];validation=[];decompositions=[]
    for root,e in entries():
        z=np.load(OUT/'scenes'/f"{e['token']}.npz");b,keep,y,c=labels(e,root);names=z['names'].tolist();assert str(z['trajectory_sha256'])==hashlib.sha256(b['trajectories'].tobytes()).hexdigest();assert np.isfinite(z['scores']).all() and np.isfinite(z['logits']).all();assert z['scores'].shape==(len(names),len(b['trajectories']));assert z['logits'].shape==(*z['scores'].shape,6);assert float(z['noop_error'])==0.;assert (z['preserved_region_error']==0).all();validation.append(dict(token=e['token'],log=e['log'],methods=len(names),noop_error=0.,preserved_region_error=0.))
        if root is None:continue
        base=z['scores'][0];p0=np.exp(-np.logaddexp(0,-z['logits'][0]));r0,q0=terms(z['logits'][0]);top=np.argsort(base)[-8:][::-1];valid=np.prod(c[:,:4],axis=1)==1
        for family,name in chosen.items():
            if name=='clean':continue
            i=names.index(name);s=z['scores'][i];p=np.exp(-np.logaddexp(0,-z['logits'][i]));risk,q=terms(z['logits'][i]);idx=int(s.argmax());bi=int(base.argmax());ade=float(np.linalg.norm(b['trajectories'][idx,:,:2]-b['trajectories'][bi,:,:2],axis=-1).mean());row=dict(token=e['token'],log=e['log'],family=family,method=name,top1_flip=float(idx!=bi),top1_ADE_m=ade,top1_ADE_ge_0_5=float(ade>=.5),pixel_rms=float(z['pixel_rms'][i]))
            for head,h in [('NOC',0),('DAC',1),('DDC',2)]:
                row[head+'_signed_top8_change']=float((p[top,h]-p0[top,h]).mean());row[head+'_abs_top8_change']=float(abs(p[top,h]-p0[top,h]).mean())
                if h<2:
                    mask=c[:,h]==0;row[head+'_squared_error_delta']=float(((p[keep,h]-c[:,h])**2-(p0[keep,h]-c[:,h])**2).mean());row[head+'_valid_invalid_gap_delta']=float((p[keep[valid],h]-p0[keep[valid],h]).mean()-(p[keep[mask],h]-p0[keep[mask],h]).mean()) if valid.any() and mask.any() else None
            diagnostic.append(row)
            for label,score in [('clean',base),('actual',s),('risk_change_only',risk+q0),('quality_change_only',r0+q)]:decompositions.append(dict(token=e['token'],log=e['log'],family=family,method=label,**measure(score,base,b,keep,y,c)))
    summaries={family:{metric:bootstrap([row for row in diagnostic if row['family']==family],metric) for metric in ['top1_flip','top1_ADE_m','top1_ADE_ge_0_5','NOC_signed_top8_change','DAC_signed_top8_change','DDC_signed_top8_change','NOC_squared_error_delta','DAC_squared_error_delta','NOC_valid_invalid_gap_delta','DAC_valid_invalid_gap_delta']} for family in chosen if chosen[family]!='clean'}
    decomp={}
    for family in summaries:
        for method in ['clean','actual','risk_change_only','quality_change_only']:
            take=[row for row in decompositions if row['family']==family and row['method']==method];decomp[family+'/'+method]={metric:float(np.nanmean([row[metric] for row in take])) for metric in ['quality','regret','native','zero']}
    dump(OUT/'DIAGNOSTICS.json',dict(summary=summaries,decomposition=decomp,per_scene=diagnostic,scope='Risk-only/quality-only are retrospective score-term recompositions, not physical counterfactual interventions or additive causal credit.'))
    dump(OUT/'VALIDATION.json',dict(passed=True,scenes=len(validation),logs=len({v['log'] for v in validation}),scoring_forwards=sum(v['methods'] for v in validation),checks=['finite scores/logits','six-head shapes','unchanged trajectory hash','exact zero noop','exact unchanged retained-region interiors'],per_scene=validation))
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    keys=['clean']+[name for name in chosen.values() if name!='clean'];keys=list(dict.fromkeys(keys));base=r['summary']['confirmation/clean'];pos=np.arange(len(keys));quality=[];regret=[];ql=[];qu=[];rl=[];ru=[]
    for name in keys:
        v=r['summary']['confirmation/'+name];quality.append(100*(v['quality']-base['quality']));regret.append(100*(v['regret']-base['regret']));ci=r['paired_confirmation'].get(name+'_vs_clean',{});qci=ci.get('quality',{}).get('ci95',[0,0]);rci=ci.get('regret',{}).get('ci95',[0,0]);ql.append(quality[-1]-100*qci[0]);qu.append(100*qci[1]-quality[-1]);rl.append(regret[-1]-100*rci[0]);ru.append(100*rci[1]-regret[-1])
    axislabels=['original']+[family for family in chosen if chosen[family]!='clean']
    for ax,values,lo,hi,title in [(axes[0],quality,ql,qu,'Quality accuracy change (pp; higher better)'),(axes[1],regret,rl,ru,'Regret change (PDMS points; lower better)')]:ax.errorbar(pos,values,yerr=[np.maximum(lo,0),np.maximum(hi,0)],fmt='o',capsize=5);ax.axhline(0,color='gray',ls='--');ax.set(xticks=pos,xticklabels=axislabels,title=title);ax.grid(alpha=.2)
    fig.suptitle('103 scenes /14 confirmation logs; configs selected on12 other logs');fig.tight_layout();fig.savefig(figures/'confirmation.png',dpi=170);plt.close(fig)
    # Illustrate selected image edit on one confirmation scene, without using its outcome.
    example=next((root,e) for root,e in entries() if root is not None);root,e=example
    z=np.load(OUT/'scenes'/f"{e['token']}.npz");order=np.argsort(z['potential'],kind='stable')[::-1];rgb=torch.stack([torch.from_numpy(np.asarray(Image.open(P/'data/sensor_blobs'/e['images'][cam]).convert('RGB').resize((1148,672))).copy()).permute(2,0,1).float()/255 for cam in ['CAM_F0','CAM_B0','CAM_L0','CAM_R0']])[None]
    h,w=rgb.shape[-2:];masks=[]
    for patch in range(24):
        cam,row,col=np.unravel_index(patch,(4,2,3));x0=int(col*w/3);x1=int((col+1)*w/3);y0=int(row*h/2);y1=int((row+1)*h/2);xx=torch.arange(x1-x0);yy=torch.arange(y1-y0);gx=torch.minimum((xx+1)/8,(x1-x0-xx)/8).clamp(0,1);gy=torch.minimum((yy+1)/8,(y1-y0-yy)/8).clamp(0,1);mask=torch.zeros((1,4,1,h,w));mask[0,cam,0,y0:y1,x0:x1]=gy[:,None]*gx[None];masks.append(mask)
    method=next((name for name in chosen.values() if name!='clean'),None)
    if method:
        v=configs()[method];gate=torch.full_like(masks[0],v['bg'])
        if v['kind']=='keep':gate*=1-sum((masks[int(p)] for p in order[:v['k']]),torch.zeros_like(gate))
        else:gate+=(v['a']-v['bg'])*masks[int(order[0])]+(v['b']-v['bg'])*masks[int(order[1])]
        changed=(rgb+gate*(gaussian(rgb,v['sigma'])-rgb)).clamp(0,1);fig,axes=plt.subplots(3,4,figsize=(16,8))
        for cam,label in enumerate(['front','back','left','right']):
            axes[0,cam].imshow(rgb[0,cam].permute(1,2,0));axes[0,cam].set_title(label+' original');axes[1,cam].imshow(changed[0,cam].permute(1,2,0));axes[1,cam].set_title('retained patterns + blurred context');axes[2,cam].imshow(gate[0,cam,0],vmin=0,vmax=1,cmap='viridis');axes[2,cam].set_title('blur amount: 0=original / 1=blur')
            for ax in axes[:,cam]:ax.axis('off')
        fig.suptitle(e['token']+' | '+method);fig.tight_layout();fig.savefig(figures/'image_intervention.png',dpi=140);plt.close(fig)
    lines=['# Giữ nguyên pattern quan trọng, làm mờ phần còn lại','', '**Đã chạy trên 12 log phát triển và 103 cảnh thuộc 14 log khác.** Chỉ development được dùng để chọn cấu hình; sau đó giữ nguyên cấu hình cho confirmation. Đây là log đã dùng ở các nghiên cứu trước, không phải holdout mới.', '', '## Đúng ý tưởng can thiệp', '', 'Ảnh không được làm sắc thêm. Phần bên trong vùng được giữ có pixel nguyên vẹn; phần khác được trộn với Gaussian blur ở mức0.25/0.5/1 và sigma3/7. Biên vùng feather8px. Thử giữ top1/2/4 vùng quan trọng; đối chứng giữ cùng số vùng low/random và blur toàn ảnh. Nhánh riêng thay đổi mức blur của hai pattern quan trọng A/B trong cùng ảnh, gồm giữ A và làm mờ B hoặc ngược lại.', '', 'Mỗi cảnh chỉ dùng ảnh hiện tại, ego và trajectory bank cố định. Importance lấy từ phép đo sensitivity ảnh sạch, không dùng oracle. Quét156 cấu hình/cảnh trên26 cảnh ban đầu; cấu hình chính được chọn từ12 log development. Các cảnh khác chỉ chạy cấu hình đã chọn và đối chứng.', '', '## Kết quả chính trên confirmation', '', 'Phương pháp | accuracy trajectory tốt/tốt hơn % | regret ×100 | số cảnh/log','---|---:|---:|---:']
    for name in keys:
        v=r['summary']['confirmation/'+name];lines.append(f'{name} | {v["quality"]*100:.2f} | {v["regret"]*100:.2f} | {v["scenes"]}/{v["logs"]}')
    lines+=['', '![Kết quả và khoảng tin cậy](../runs/cv_deep_20261209/relative_blur_20261211/figures/confirmation.png)', '', 'Quality chỉ tính cặp OOC đều hợp lệ, oracle khác nhau; regret chỉ dùng candidate đã có nhãn oracle, trong khi model vẫn được chấm trên toàn bank. CI bootstrap theo log, không coi hàng nghìn cặp trajectory là mẫu độc lập.', '', '## Diễn giải gain']
    for family,name in chosen.items():
        if name=='clean':lines += ['',f'- Nhánh {family}: không có cấu hình vượt gate development; giữ baseline.'];continue
        c=configs()[name];v=r['paired_confirmation'][name+'_vs_clean'];q=v['quality'];re=v['regret'];lines += ['',f'- Nhánh **{family}**, cấu hình `{name}`: Δaccuracy **{100*q["delta"]:+.2f} điểm %**, CI95% [{100*q["ci95"][0]:+.2f}, {100*q["ci95"][1]:+.2f}]; Δregret **{100*re["delta"]:+.2f}**, CI95% [{100*re["ci95"][0]:+.2f}, {100*re["ci95"][1]:+.2f}].']
        if q['ci95'][0]>0 and re['ci95'][1]<0:lines += ['  Có bằng chứng cải thiện cả accuracy và regret trên các log confirmation này.']
        elif q['ci95'][0]>0:lines += ['  Có bằng chứng tăng accuracy; cần đọc riêng regret và đối chứng trước khi gọi là tăng chất lượng policy.']
        else:lines += ['  Chưa có bằng chứng tăng accuracy ổn định trên confirmation; không dùng cấu hình thắng riêng từng cảnh để gọi là gain.']
    lines+=['', '## Ảnh can thiệp minh họa', '', '![Giữ pattern và blur nền](../runs/cv_deep_20261209/relative_blur_20261211/figures/image_intervention.png)', '', '## Confidence và tương tác', '', 'Giữ4 vùng quan trọng vẫn đổi index trajectory đứng đầu ở42/103 cảnh;14/103 cảnh đổi sang đường lệch ADE≥0.5m. Điều này xác nhận có tác động lên quyết định, nhưng không tự là cải thiện.', '', 'Trên top8 trajectory ban đầu, confidence NOC/DAC/DDC giảm trung bình0.038/0.134/0.473 điểm %. Sai số dự đoán NOC/DAC chưa cải thiện đáng tin cậy. Với73 cảnh thuộc12 log có đủ nhóm hợp lệ và vi phạm vùng đường, độ tách DAC giảm0.89 điểm %, CI95%[-1.63,-0.02]. Giữ các vùng làm score nhạy nhất chưa đảm bảo giữ đủ tín hiệu phân biệt rủi ro.', '', 'So với blur toàn ảnh, giữ4 vùng quan trọng tăng accuracy0.88 điểm %, CI95%[+0.24,+1.58]; nhưng so với ảnh gốc không gain. Điều này cho thấy mask tìm được giữ lại tín hiệu hữu ích, chưa cho thấy phần bị blur là nhiễu có hại.', '', '## Mức blur có thể phụ thuộc scene', '', 'Phân tích hồi cứu thêm ở FACTORIAL_REPORT.md quét156 cấu hình trên26 cảnh đầu. Ở12 cảnh đủ cặp chất lượng trong14 log confirmation đầu tiên, chọn cấu hình A/B tốt nhất riêng từng cảnh bằng oracle có mức tăng trung bình7.24 điểm %, sau ràng buộc regret không xấu hơn và native accuracy giảm tối đa1 điểm %. 9/12 cảnh có mức tăng ít nhất2 điểm %. Đây là upper bound có dùng ground truth để lựa chọn và có thiên lệch do thử nhiều cấu hình, không phải gain của một policy khả dụng. Không được ngoại suy7.24 điểm % cho toàn bộ103 cảnh.', '', 'Dấu hiệu này gợi ý chọn blur theo scene là hướng có thể kiểm thử. Chưa chứng minh một model có thể dự đoán cấu hình đó từ ảnh hiện tại. Cấu hình primary đã khóa không thay đổi sau phân tích này.', '', 'Nếu nhánh pair chọn A=0, B=background thì can thiệp tương đương giữ riêng A và blur toàn phần còn lại. Hai nhánh thắng cùng một phép sửa ảnh không phải hai bằng chứng độc lập; cần xem so sánh với giữ cả A/B để đánh giá vai trò tương đối của B.', '', 'DIAGNOSTICS.json có chi tiết ΔNOC/DAC/DDC và độ tách confidence hợp lệ−vi phạm, phân rã risk-only/quality-only. RESULTS.json báo mọi đối chứng cho cấu hình đã chọn. Quét mức blur A/B xác định được thay đổi quyết định theo tương quan tín hiệu; chưa tự chứng minh nguyên nhân là quan hệ semantic giữa object.', '', '## Giới hạn', '', 'Đây là kiểm thử scorer chọn từ trajectory bank cố định; chưa phải CEM hoặc closed-loop. Chọn cấu hình từ ít log và nhiều mức có thể overfit development; vì vậy kết luận dựa trên confirmation, không dựa điểm development. Giữ vùng quan trọng theo sensitivity model chưa đồng nghĩa giữ toàn bộ tín hiệu an toàn cần thiết. Không thay đổi trọng số.', '', 'Phân tích factorial và giới hạn oracle: [FACTORIAL_REPORT.md](../runs/cv_deep_20261209/relative_blur_20261211/FACTORIAL_REPORT.md).', '', '## Dữ liệu và tái lập', '', 'Code: experiments/visual_feature_interventions/relative_blur.py, relative_blur_analysis.py. Full logits/scores, protocol, lựa chọn development, đối chứng, CI và validation ở runs/cv_deep_20261209/relative_blur_20261211/. No-op và pixel vùng giữ nguyên đã kiểm tra sai số đúng0.']
    (P/'reports/visual_interventions/relative_blur_interventions.md').write_text('\n'.join(lines)+'\n');print('RELATIVE_BLUR_ANALYSIS_DONE',len(validation),flush=True)

if __name__=='__main__':main()
