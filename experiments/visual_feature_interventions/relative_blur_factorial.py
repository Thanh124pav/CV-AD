"""Retrospective failure localization; never reselect deployed configuration."""
from relative_blur import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    records=[]
    for root,e in cohort():
        z=np.load(OUT/'scenes'/f"{e['token']}.npz");b,keep,y,c=labels(e,root)
        for i,name in enumerate(z['names']):records.append(dict(token=e['token'],log=e['log'],split='development' if root is None else 'exploratory14',method=str(name),**measure(z['scores'][i],z['scores'][0],b,keep,y,c)))
    groups={}
    for split in ['development','exploratory14']:
        for name in ['clean']+list(configs()):
            take=[r for r in records if r['split']==split and r['method']==name];groups[split+'/'+name]={m:float(np.nanmean([r[m] for r in take])) for m in ['quality','regret','native']}
    ceilings=[]
    for root,e in cohort():
        take=[r for r in records if r['token']==e['token']];base=next(r for r in take if r['method']=='clean')
        if not np.isfinite(base['quality']):continue
        for family in ['keep','pair']:
            options=[r for r in take if r['method']!='clean' and configs()[r['method']]['kind']==family and (family!='keep' or configs()[r['method']]['mask']=='high')];best=max(options+[base],key=lambda r:r['quality']);gated=[r for r in options if r['regret']<=base['regret'] and r['native']>=base['native']-.01];safe=max(gated+[base],key=lambda r:r['quality']);ceilings.append(dict(token=e['token'],log=e['log'],split=base['split'],family=family,baseline_quality=base['quality'],best_method=best['method'],oracle_best_quality_gain=best['quality']-base['quality'],oracle_best_native_delta=best['native']-base['native'],oracle_best_regret_delta=best['regret']-base['regret'],oracle_constrained_method=safe['method'],oracle_constrained_quality_gain=safe['quality']-base['quality']))
    cs={}
    for split in ['development','exploratory14']:
        for family in ['keep','pair']:
            take=[r for r in ceilings if r['split']==split and r['family']==family];cs[split+'/'+family]=dict(scenes=len(take),mean_oracle_best_quality_gain=float(np.mean([r['oracle_best_quality_gain'] for r in take])),mean_oracle_constrained_quality_gain=float(np.mean([r['oracle_constrained_quality_gain'] for r in take])),scenes_constrained_gain_ge2pp=sum(r['oracle_constrained_quality_gain']>=.02 for r in take))
    dump(OUT/'FACTORIAL_AUDIT.json',dict(groups=groups,oracle_assisted_ceilings=cs,per_scene_ceilings=ceilings,scope='All156 configurations on original26 diagnostic scenes. Other89 confirmation scenes only selected methods. Oracle-best-per-scene is optimistic descriptive upper bound using evaluation outcomes, NOT a realizable policy or confirmed gain. No re-selection of primary method.'))
    fig,axes=plt.subplots(2,3,figsize=(13,7));levels=[0.,.25,.5,1.]
    for row,split in enumerate(['development','exploratory14']):
        base=groups[split+'/clean']['quality']
        for col,bg in enumerate([.25,.5,1.]):
            grid=np.array([[100*(groups[split+f'/pair_s3_bg{bg}_a{a}_b{b}']['quality']-base) for b in levels] for a in levels]);v=axes[row,col].imshow(grid,cmap='RdBu',vmin=-25,vmax=25);axes[row,col].set(xticks=range(4),xticklabels=levels,yticks=range(4),yticklabels=levels,xlabel='Blur B',ylabel='Blur A',title=f'{split}: background blur {bg}')
            for a in range(4):
                for b in range(4):axes[row,col].text(b,a,f'{grid[a,b]:+.1f}',ha='center',va='center',fontsize=8)
    fig.suptitle('Quality accuracy delta (pp); sigma3; exploratory grid, no confirmation re-selection');fig.tight_layout();fig.savefig(OUT/'figures/factorial.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,split in zip(axes,['development','exploratory14']):
        base=groups[split+'/clean']['quality']
        for strength in [.25,.5,1.]:
            vals=[100*(groups[split+f'/keep_high_k{k}_s3_b{strength}']['quality']-base) for k in [1,2,4]];ax.plot([1,2,4],vals,'o-',label=f'background {strength}')
        ax.axhline(0,color='gray',ls='--');ax.set(title=split,xlabel='Number of preserved high-potential regions',ylabel='Quality accuracy delta (pp)',xticks=[1,2,4]);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'figures/retained_count.png',dpi=160);plt.close(fig)
    lines=['# Phân tích fail ở đâu khi giảm tín hiệu cạnh tranh','', 'Phân tích hồi cứu trên26 cảnh quét đầy đủ. Không thay đổi lựa chọn cấu hình primary. 14 cảnh exploratory là một phần của103 confirmation; không gọi đây là kiểm định mới.', '', '## Giữ quá ít vùng có thể làm mất tín hiệu cần thiết','', 'Tập | số vùng giữ | blur nền | quality % | chênh lệch vs ảnh gốc (điểm %)','---|---:|---:|---:|---:']
    for split in ['development','exploratory14']:
        base=groups[split+'/clean']['quality']
        for k in [1,2,4]:
            v=groups[split+f'/keep_high_k{k}_s3_b0.5'];lines.append(f'{split} | {k} | 0.5 | {100*v["quality"]:.2f} | {100*(v["quality"]-base):+.2f}')
    lines+=['', '![Số vùng cần giữ](figures/retained_count.png)', '', '## Thay đổi tương quan blur A/B','', '![Factorial A/B](figures/factorial.png)', '', 'Các ô dùng ground truth để xem sensitivity của quality, không phải quy tắc lựa chọn khả dụng lúc inference. Một ô thắng trung bình trên14 cảnh không thay thế cấu hình đã khóa từ development.', '', '## Nếu biết trước ground truth từng cảnh thì sao?', '', 'Số dưới là oracle-assisted upper bound: chọn cấu hình tốt nhất riêng từng cảnh sau khi nhìn nhãn. Nó có thiên lệch do thử nhiều cấu hình và không phải gain của một model đã học.',json.dumps(cs,indent=2), '', 'Constrained upper bound chỉ giữ cấu hình có regret không xấu hơn baseline và native accuracy giảm tối đa1 điểm % ở chính cảnh đó. Nếu upper bound lớn nhưng cấu hình cố định không gain, đây là động lực cho policy điều chỉnh theo scene; chưa có bằng chứng một regressor có thể đạt upper bound này.']
    (OUT/'FACTORIAL_REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps(cs,indent=2))

if __name__=='__main__':main()
