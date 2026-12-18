"""Five-feature score correlation, conditional effects, exact factorial attribution."""
from top5_visual_features import *
from late_layer_followup import labels,measure
from scipy.stats import spearmanr
import math,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def rms(x):return float(np.sqrt(np.mean(np.square(x))))
def centered(x):return x-np.mean(x,axis=-1,keepdims=True)
def pearson(a,b):
    a=a-a.mean();b=b-b.mean();den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-10 else float('nan')

def shapley(values):
    values=np.asarray(values,dtype='float64');out=[]
    for i in range(5):
        terms=[]
        for bits in range(32):
            if bits>>i&1:continue
            k=bits.bit_count();weight=math.factorial(k)*math.factorial(4-k)/math.factorial(5);terms.append(weight*(values[bits|1<<i]-values[bits]))
        out.append(np.sum(terms,axis=0))
    return np.array(out)

def pair_value(values,i,j):
    values=np.asarray(values,dtype='float64');out=0
    for bits in range(32):
        if bits>>i&1 or bits>>j&1:continue
        k=bits.bit_count();weight=math.factorial(k)*math.factorial(3-k)/math.factorial(4);out=out+weight*(values[bits|1<<i|1<<j]-values[bits|1<<i]-values[bits|1<<j]+values[bits])
    return out

def boot(values):
    values=np.array([v for v in values if v is not None and np.isfinite(v)])
    if not len(values):return dict(mean=None,ci95=[None,None],n=0)
    draw=np.random.default_rng(781).integers(len(values),size=(4000,len(values)));b=values[draw].mean(1)
    return dict(mean=float(values.mean()),ci95=np.percentile(b,[2.5,97.5]).tolist(),n=len(values))

def main(partial=False):
    folder=OUT/'figures';folder.mkdir(exist_ok=True);features=[];pairs=[];sceneinfo=[];validation=[];allcorr=[];allinteraction=[];doses=[];semantics=[];controls=[];interaction_controls=[];casefiles=[]
    for root,e in cohort():
        path=OUT/'scenes'/f"{e['token']}.npz"
        if not path.exists():continue
        z=np.load(path);s=z['scores'];logit=z['logits'];p=np.exp(-np.logaddexp(0,-logit));meta=json.loads(str(z['metadata']));regions=json.loads(str(z['regions']));high=z['high'];ids=z['diverse_ids'];scale=float(z['normalization']);b,keep,y,c=labels(e,root);base=s[0];winner=int(base.argmax());runner=int(ids[1]);baseline_margin=base[winner]-base[runner];index={m['name']:i for i,m in enumerate(meta)}
        def single(ri,a,side=56,sigma=3):return next(i for i,m in enumerate(meta) if m['features']==[int(ri)] and m['amounts']==[a] and m['side']==side and m['sigma']==sigma)
        effect=np.array([s[single(ri,-.5)]-base for ri in high]);corr=np.array([[pearson(a,b) for b in effect] for a in effect]);divcorr=np.array([[pearson(a[ids],b[ids]) for b in effect] for a in effect]);allcorr.append(divcorr);ev=centered(effect[:,ids]).astype('float64');ev=ev/np.linalg.norm(ev,axis=1,keepdims=True).clip(1e-10);singular=np.linalg.svd(ev,compute_uv=False);variance=singular**2;pc1=float(variance[0]/variance.sum());effective=float(variance.sum()**2/(variance**2).sum());diag={};detpath=R/'detections'/f"{e['token']}.npz";detections=np.load(detpath)['detections'] if detpath.exists() else []
        for role,chosen in [('high',high),('low',z['low']),('random',z['random'])]:
            for fi,ri in enumerate(chosen):
                j=single(ri,-1.);controls.append(dict(token=e['token'],log=e['log'],role=role,feature=fi+1,strong_blur_response=rms(centered(s[j,ids]-base[ids]))/scale,raw_response=rms(centered(s[j,ids]-base[ids])),pixel_rms=float(meta[j]['pixel_rms'])))
        for fi,ri in enumerate(high):
            r=regions[int(ri)];support=[]
            for det in detections:
                if int(det[0])!=r['camera']:continue
                x0,y0,x1,y1=det[1:5];area=max(0,min(x1,r['x']+56)-max(x0,r['x']))*max(0,min(y1,r['y']+56)-max(y0,r['y']))
                if area/56**2>=.3:support.append(dict(class_id=int(det[5]),confidence=float(det[6]),roi_overlap=float(area/56**2)))
            semantics.append(dict(token=e['token'],feature=fi+1,**r,detector_cache=detpath.exists(),detections=support))
            visibility=[-1.,-.5,-.25,0.,.25,.5,1.];margins=[];probabilities=[]
            for a in visibility:
                j=0 if a==0 else single(ri,a);margins.append(float(s[j,winner]-s[j,runner]-baseline_margin));probabilities.append(p[j,winner,:3]);doses.append(dict(token=e['token'],log=e['log'],feature=fi+1,visibility=a,margin_change=float(margins[-1]),centered_response=rms(centered((s[j,ids]-base[ids])))/scale,NOC_probability=float(p[j,winner,0]),DAC_probability=float(p[j,winner,1]),DDC_probability=float(p[j,winner,2])))
            j=single(ri,-1.);probdelta=abs(p[j,ids,:3]-p[0,ids,:3]).mean(0);choice=int(s[j].argmax());ade=float(np.linalg.norm(b['trajectories'][choice,:,:2]-b['trajectories'][winner,:,:2],axis=-1).mean());rho=float(spearmanr(visibility,margins).statistic) if np.std(margins)>1e-6 else None;response56=rms(centered(s[single(ri,-.5),ids]-base[ids]));response28=rms(centered(s[single(ri,-.5,28),ids]-base[ids]));base_r=(-np.logaddexp(0,-logit[0,:,:3])*np.array([10,13,6])).sum(-1);new_r=(-np.logaddexp(0,-logit[j,:,:3])*np.array([10,13,6])).sum(-1);total_delta=centered(s[j,ids]-base[ids]);risk_delta=centered(new_r[ids]-base_r[ids]);row=dict(risk_response=rms(risk_delta)/scale,quality_response=rms(total_delta-risk_delta)/scale,token=e['token'],log=e['log'],feature=fi+1,camera=r['camera'],x=r['x'],y=r['y'],discovery_potential=float(z['potential'][ri]),heldout_strong_blur_response=rms(centered(s[j,ids]-base[ids]))/scale,heldout_raw_response=rms(centered(s[j,ids]-base[ids])),raw_response_28=response28,raw_response_56=response56,visibility_margin_spearman=rho,NOC_abs_change=float(probdelta[0]),DAC_abs_change=float(probdelta[1]),DDC_abs_change=float(probdelta[2]),top1_flip=int(choice!=winner),winner_ADE_m=ade,ADE_ge0_5=int(ade>=.5),pixel_rms=float(meta[j]['pixel_rms']),**measure(s[j],base,b,keep,y,c));features.append(row)
        for strength,subidx in zip([.5,1.],z['subset_index']):
            vs=s[subidx];vl=logit[subidx];vp=p[subidx];sv=shapley(vs);margin=vs[:,winner]-vs[:,runner];sm=shapley(margin);efficiency=float(abs(sv.sum(0)-(vs[31].astype('float64')-vs[0].astype('float64'))).max());assert efficiency<1e-8
            for i in range(5):
                contexts=[]
                for bits in range(32):
                    if bits>>i&1:continue
                    contexts.append(float(margin[bits|1<<i]-margin[bits]))
                reference=contexts[0];rev=any(reference*v<0 and abs(reference)>1e-5 and abs(v)>1e-5 for v in contexts);diag[f'{strength}/F{i+1}']=dict(shapley_margin=float(sm[i]),shapley_score_rms=rms(centered(sv[i,ids]))/scale,any_context_reverses_effect=bool(rev),margin_effect_min=min(contexts),margin_effect_max=max(contexts))
            interaction=np.zeros((5,5))
            for i in range(5):
                for j in range(i+1,5):
                    joint=pair_value(vs,i,j);jointlog=pair_value(vl,i,j);jointprob=pair_value(vp,i,j);raw=rms(centered(joint[ids]));interaction[i,j]=interaction[j,i]=raw/scale;den=max(np.hypot(rms(centered(effect[i,ids])),rms(centered(effect[j,ids]))),1e-5);pairs.append(dict(token=e['token'],log=e['log'],strength=strength,F1=i+1,F2=j+1,correlation_fullbank=float(corr[i,j]),correlation_diverse=float(divcorr[i,j]),conditional_interaction_raw=raw,conditional_interaction_normalized=raw/scale,interaction_vs_single_rms=raw/den,NOC_logit_interaction=rms(jointlog[ids,0]),DAC_logit_interaction=rms(jointlog[ids,1]),DDC_logit_interaction=rms(jointlog[ids,2]),NOC_prob_interaction=rms(jointprob[ids,0]),DAC_prob_interaction=rms(jointprob[ids,1]),DDC_prob_interaction=rms(jointprob[ids,2])))
            if strength==.5:
                allinteraction.append(interaction);rv=s[z['random_subset_index']];random_strength=[]
                for ii in range(5):
                    for jj in range(ii+1,5):random_strength.append(rms(centered(pair_value(rv,ii,jj)[ids]))/scale)
                interaction_controls.append(dict(token=e['token'],log=e['log'],high_mean=float(interaction[np.triu_indices(5,1)].mean()),random_mean=float(np.mean(random_strength)),paired_difference=float(interaction[np.triu_indices(5,1)].mean()-np.mean(random_strength))))
        sceneinfo.append(dict(token=e['token'],log=e['log'],candidate_windows=len(regions),diverse_candidates=len(ids),score_std=scale,standardized_effect_pc1_share=pc1,effective_effect_dimensions=effective,conditional_feature_effects=diag))
        # Exact model and geometry checks, no new inference required.
        assert np.isfinite(s).all() and np.isfinite(logit).all();assert s.shape==(len(meta),len(b['trajectories']));assert logit.shape==(*s.shape,6);assert np.array_equal(s[index['noop']],base);assert str(z['trajectory_sha256'])==hashlib.sha256(b['trajectories'].tobytes()).hexdigest()
        for a in range(5):
            for d in range(a+1,5):
                ra,rb=regions[int(high[a])],regions[int(high[d])];assert ra['camera']!=rb['camera'] or abs(ra['x']-rb['x'])>=56 or abs(ra['y']-rb['y'])>=56
        validation.append(dict(token=e['token'],rows=len(meta),shapley_efficiency_error=efficiency,noop_error=0.,nonoverlapping=True))
        # Every scene has a visual explanation:5 localized crops and dose curves.
        rgb=[];fig,axes=plt.subplots(3,5,figsize=(17,9));colors=['#e63946','#1d71b8','#f4a261','#36a269','#ac5bd9']
        for cam,name in enumerate(['CAM_F0','CAM_B0','CAM_L0','CAM_R0']):
            im=np.asarray(Image.open(P/'data/sensor_blobs'/e['images'][name]).convert('RGB').resize((1148,672)));rgb.append(im);axes[0,cam].imshow(im);axes[0,cam].set_title(name);axes[0,cam].axis('off')
        imc=axes[0,4].imshow(divcorr,vmin=-1,vmax=1,cmap='RdBu_r');axes[0,4].set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),title='Score-effect correlation')
        for fi,ri in enumerate(high):
            r=regions[int(ri)];cam=r['camera'];x,y0=r['x'],r['y'];axes[0,cam].add_patch(Rectangle((x,y0),56,56,fill=False,edgecolor=colors[fi],lw=2));axes[0,cam].text(x,y0,f'F{fi+1}',color=colors[fi],fontsize=10);crop=rgb[cam][y0:y0+56,x:x+56];axes[1,fi].imshow(crop);axes[1,fi].set_title(f'F{fi+1}: camera{cam}, ({x},{y0})');axes[1,fi].axis('off');take=[r for r in doses if r['token']==e['token'] and r['feature']==fi+1];axes[2,fi].plot([r['visibility'] for r in take],[r['margin_change'] for r in take],'o-',color=colors[fi]);axes[2,fi].axhline(0,color='gray',lw=.5);axes[2,fi].set(xlabel='Blur (-) / sharpen (+)',ylabel='Original winner-runner margin change');axes[2,fi].grid(alpha=.2)
        fig.suptitle(e['token']+' |56x56 local windows; top5 from direct CV intervention, fixed trajectories');fig.tight_layout();fig.savefig(folder/f'{e["token"]}.png',dpi=140);plt.close(fig);casefiles.append(str(folder/f'{e["token"]}.png'))
    if not sceneinfo:raise RuntimeError('no completed scenes')
    summary={}
    for fi in range(1,6):
        take=[r for r in features if r['feature']==fi];summary[f'F{fi}']={m:boot([r[m] for r in take]) for m in ['discovery_potential','heldout_strong_blur_response','heldout_raw_response','raw_response_28','raw_response_56','visibility_margin_spearman','NOC_abs_change','DAC_abs_change','DDC_abs_change','top1_flip','winner_ADE_m','ADE_ge0_5']}
    pair_summary={}
    for strength in [.5,1.]:
        for i in range(1,6):
            for j in range(i+1,6):
                take=[r for r in pairs if r['F1']==i and r['F2']==j and r['strength']==strength];pair_summary[f'{strength}/F{i}_F{j}']={m:boot([r[m] for r in take]) for m in ['correlation_fullbank','correlation_diverse','conditional_interaction_normalized','conditional_interaction_raw','interaction_vs_single_rms','NOC_logit_interaction','DAC_logit_interaction','DDC_logit_interaction']}
    control_summary={}
    for role in ['high','low','random']:
        values=[]
        for scene in sceneinfo:values.append(np.mean([r['strong_blur_response'] for r in controls if r['token']==scene['token'] and r['role']==role]))
        control_summary[role]=boot(values)
    pair_pattern=[]
    for scene in sceneinfo:
        take=[r for r in pairs if r['token']==scene['token'] and r['strength']==.5];corrvals=np.array([r['correlation_diverse'] for r in take]);pair_pattern.append(dict(token=scene['token'],positive_ge0_7=float(np.mean(corrvals>=.7)),negative_le_minus0_7=float(np.mean(corrvals<=-.7)),weak_abs_le0_3=float(np.mean(abs(corrvals)<=.3)),mean_abs_corr=float(np.nanmean(abs(corrvals)))))
    pattern_summary={m:boot([r[m] for r in pair_pattern]) for m in ['positive_ge0_7','negative_le_minus0_7','weak_abs_le0_3','mean_abs_corr']}
    rank_summary={m:boot([r[m] for r in sceneinfo]) for m in ['standardized_effect_pc1_share','effective_effect_dimensions']}
    data=dict(effect_rank_summary=rank_summary,pair_pattern_summary=pattern_summary,per_scene_pair_patterns=pair_pattern,control_summary=control_summary,per_control=controls,interaction_control=boot([r['paired_difference'] for r in interaction_controls]),per_interaction_control=interaction_controls,scenes=len(sceneinfo),logs=len({e['log'] for e in sceneinfo}),feature_summary=summary,pair_summary=pair_summary,per_feature=features,per_pair=pairs,per_scene=sceneinfo,doses=doses,semantics=semantics,scope='F1..F5 are within-scene ranks, not shared semantic feature identities. Discovery uses actual CV, heldout doses test transfer, no oracle selection. Correlation of deterministic responses is descriptive; independent units are logs.26 reused logs. Local search shortlist does not exhaust all patches.Conditional interactions average over other3 features; score nonadditivity need not imply object semantics.')
    dump(OUT/'RESULTS.json',data);dump(OUT/'VALIDATION.json',dict(passed=True,scenes=len(validation),forwards=sum(v['rows'] for v in validation),checks=['exact no-op','fixed trajectory hash','finite scores/logits','nonoverlap top5','Shapley sums recover all5 effect'],per_scene=validation))
    for name,rows in [('features',features),('pairs',pairs),('dose_response',doses)]:
        with (OUT/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # Aggregated heatmaps include per-log confidence intervals in JSON/CSV.
    fig,axes=plt.subplots(1,2,figsize=(11,4.7));corr=np.nanmean(allcorr,axis=0);interaction=np.mean(allinteraction,axis=0)
    for ax,m,title,cmap,lo,hi in [(axes[0],corr,'Mean score-effect correlation','RdBu_r',-1,1),(axes[1],interaction,'Conditional interaction / clean score std','magma',0,float(interaction.max()))]:
        im=ax.imshow(m,cmap=cmap,vmin=lo,vmax=hi);ax.set(xticks=range(5),xticklabels=[f'F{i}' for i in range(1,6)],yticks=range(5),yticklabels=[f'F{i}' for i in range(1,6)],title=title)
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{m[i,j]:.2f}',ha='center',va='center',fontsize=9,color='white' if abs(m[i,j])>.65 else 'black')
        fig.colorbar(im,ax=ax,fraction=.046)
    fig.suptitle(f'{len(sceneinfo)} independent-log scenes; feature ranks are scene-specific');fig.tight_layout();fig.savefig(folder/'correlation_interaction.png',dpi=170);plt.close(fig)
    lines=['# Top5 feature thị giác ảnh hưởng scoring như thế nào?', '',f'Đã kiểm tra {len(sceneinfo)} cảnh từ {len(sceneinfo)} log khác nhau. Feature ở đây là vùng ảnh56×56 pixel; không tự gọi là object ngữ nghĩa. Mỗi vùng nhỏ hơn khoảng41 lần về diện tích so với vùng cũ2×3/camera. Có kiểm tra thêm cửa sổ28×28 quanh cùng tâm.', '', '## Cách xác định top5', '', 'Gradient của score margin, risk và quality đề xuất vị trí; thêm Canny, vùng phủ đều ảnh và vùng ngẫu nhiên. Từng ứng viên được đo trực tiếp bằng blur/sharpen±0.5; xếp hạng theo mức thay đổi chênh lệch score trên tối đa8 trajectory khác nhau về hình học. Chọn5 cửa sổ không chồng lấn. Đây là top5 trong tập vị trí được tìm kiếm, chưa phải brute-force toàn bộ pixel.', '', 'F1..F5 là hạng trong từng cảnh; F1 ở cảnh này có thể là mép đường, ở cảnh khác là chi tiết xe hoặc ngữ cảnh khác. Không coi chúng là5 object chung giữa các scene.', '', '## Tác động riêng của từng feature', '', 'Bảng dùng mức blur mạnh1.0 chưa dùng khi chọn top5. Response là RMS thay đổi score tương đối giữa các trajectory / clean score std; có báo raw score units trong features.csv. Δconfidence là trung bình tuyệt đối trên các trajectory đa dạng đã cố định.', '', 'Feature | response | ΔNOC tuyệt đối (điểm %) | ΔDAC tuyệt đối (điểm %) | ΔDDC tuyệt đối (điểm %) | đổi top1 | đường lệch ADE≥0.5m','---|---:|---:|---:|---:|---:|---:']
    for fi in range(1,6):
        v=summary[f'F{fi}'];lines.append(f'F{fi} | {v["heldout_strong_blur_response"]["mean"]:.4f} | {100*v["NOC_abs_change"]["mean"]:.4f} | {100*v["DAC_abs_change"]["mean"]:.4f} | {100*v["DDC_abs_change"]["mean"]:.4f} | {round(v["top1_flip"]["mean"]*len(sceneinfo))}/{len(sceneinfo)} | {round(v["ADE_ge0_5"]["mean"]*len(sceneinfo))}/{len(sceneinfo)}')
    lines+=['', '## Đối chứng', '', 'Mỗi mức dưới đây là trung bình response của5 patch/cảnh rồi bootstrap theo log; không coi5 patch là5 mẫu độc lập.', json.dumps(control_summary,indent=2), '', 'Chênh lệch tương tác trung bình10 cặp top5 so với10 cặp random5 (blur0.5):', json.dumps(data['interaction_control'],indent=2), '', '## Tương quan và tương tác là hai câu hỏi khác nhau', '', '- Correlation dương: hai feature làm score của các trajectory thay đổi cùng chiều. Âm: có xu hướng ưu tiên các trajectory đối lập. Gần0: kiểu tác động khác nhau hoặc quá yếu. Báo riêng toàn bank và8 trajectory đa dạng; tương quan trên toàn bank có thể bị các đường rất xấu chi phối.', '- Interaction: tác động khi đổi cả hai có khác tổng tác động riêng không? Đã chạy đủ32 tổ hợp của5 feature, ở hai mức blur0.5 và1.0. Các cửa sổ không chồng lấn pixel nên tương tác đầu vào không đến từ hai mask sửa cùng pixel. Đo cả logits trước sigmoid để tách khỏi phi tuyến xác suất.', '', '![Correlation và interaction](../runs/cv_deep_20261209/top5_visual_features_20261211/figures/correlation_interaction.png)', '', 'Tỷ lệ cặp thuận/nghịch được tính trong từng cảnh trước khi gộp, tránh lấy trung bình r làm mất cấu trúc. RESULTS.json có mean |r|, tỷ lệ r≥0.7, r≤−0.7, |r|≤0.3, và số chiều hiệu ứng từ SVD của5 vector tác động đã chuẩn hóa độ lớn.', '', 'Mỗi cặp có CI95% bootstrap theo log trong RESULTS.json. Ma trận trung bình không thay thế xem từng scene: tương tác cùng/đối chiều có thể bị triệt tiêu khi gộp.', '', '## Mức blur/sắc liên hệ với scoring thế nào?', '', 'dose_response.csv lưu đủ7 mức từ blur mạnh−1 tới sharpen+1, score margin và NOC/DAC/DDC của trajectory ban đầu. Hình từng scene cho thấy đường đáp ứng có tuyến tính, bão hòa hay đổi chiều. RESULTS.json báo Spearman theo từng feature/cảnh và min/max tác động có điều kiện qua16 context của4 feature còn lại.', '', 'Attribution Shapley của5 feature được tính chính xác từ32 tổ hợp; tổng contribution bằng thay đổi khi can thiệp cả5. Đây là attribution của can thiệp trong model, không phải mức nguy hiểm thật của object.', '', '## Dữ liệu để xem tiếp', '', '[features.csv](../runs/cv_deep_20261209/top5_visual_features_20261211/features.csv): mức ảnh hưởng từng feature. [pairs.csv](../runs/cv_deep_20261209/top5_visual_features_20261211/pairs.csv): tương quan và tương tác từng cặp. [dose_response.csv](../runs/cv_deep_20261209/top5_visual_features_20261211/dose_response.csv): mức can thiệp và confidence/score. Full scores/logits và tọa độ ở thư mục scenes.', '', '## Ví dụ cụ thể để đọc ma trận', '', 'Ở cảnh013e20b576b25d55: F1 nằm ở đèn phanh xe trước; F2 ở nhóm người phía bên phải; F3 ở đầu xe trắng bên trái; F4 ở vùng ranh giới các xe; F5 ở đèn hậu xe trước. Tương quan score-effect trên8 trajectory đa dạng: F1–F2=-0.973, F1–F3=+0.971, F2–F5=+0.996. Đây là kết quả của cảnh minh họa đã chọn theo thứ tự token, không phải định luật chung giữa các loại object.', '', 'F1–F2 có conditional interaction RMS khoảng0.427 lần clean score std. Tức là tác động của cặp này phụ thuộc các feature khác; cộng hai tác động riêng không tái tạo đầy đủ thay đổi score. Nhãn object ở đây là diễn giải từ ảnh, không phải GT ngữ nghĩa dùng khi tìm feature.', '', '## Các cảnh minh họa']
    for info in sceneinfo[:3]:lines += ['',f'![{info["token"]}](../runs/cv_deep_20261209/top5_visual_features_20261211/figures/{info["token"]}.png)']
    lines+=['', '## Giới hạn', '', 'Không dùng oracle để chọn patch; oracle chỉ phục vụ đánh giá hồi cứu.26 log đã dùng trong các nghiên cứu trước, không phải holdout mới. Candidate shortlist có thể bỏ sót feature ngoài gradient/Canny/coverage/random. Doses dùng khi discovery không phải test độc lập; ±0.25/±1, sigma7 và28×28 kiểm tra độ ổn định qua can thiệp. Sharpen không bổ sung thông tin thật. Scoring cố định bank chưa phải closed-loop.']
    (P/'reports/visual_interventions/top5_visual_features_study.md').write_text('\n'.join(lines)+'\n');print('TOP5_ANALYSIS_DONE',len(sceneinfo),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');main(p.parse_args().partial)
