from top5_visual_analysis import *


def run():
    rows=[]
    for root,e in cohort():
        path=OUT/'cv_controls'/f"{e['token']}.npz"
        if not path.exists():continue
        z=np.load(path);base=np.load(OUT/'scenes'/f"{e['token']}.npz");meta=json.loads(str(z['metadata']));ids=base['diverse_ids'];scale=float(base['normalization']);basep=np.exp(-np.logaddexp(0,-base['logits'][0]));pp=np.exp(-np.logaddexp(0,-z['logits']))
        for i,m in enumerate(meta):
            delta=z['scores'][i,ids]-base['scores'][0,ids];prob=abs(pp[i,ids,:3]-basep[ids,:3]).mean(0);rows.append(dict(token=e['token'],log=e['log'],feature=m['feature'],kind=m['kind'],response=rms(centered(delta))/scale,pixel_rms=m['pixel_rms'],response_per_pixel_rms=rms(centered(delta))/max(m['pixel_rms'],1e-8),NOC_abs_change=float(prob[0]),DAC_abs_change=float(prob[1]),DDC_abs_change=float(prob[2])))
    summary={}
    for kind in sorted({r['kind'] for r in rows}):
        per_scene=[];energies=[]
        for root,e in cohort():
            take=[r for r in rows if r['token']==e['token'] and r['kind']==kind]
            if take:per_scene.append(np.mean([r['response'] for r in take]));energies.append(np.mean([r['pixel_rms'] for r in take]))
        summary[kind]=dict(response=boot(per_scene),pixel_rms=boot(energies))
    with (OUT/'cv_controls.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dump(OUT/'CV_CONTROLS_ANALYSIS.json',dict(summary=summary,per_feature=rows,scope='Mean-preserving Gaussian removes weighted mean RGB change BEFORE clipping, residual after clipping possible. Bilateral and edge masks not matched for RMS; report raw response and pixel RMS, no causal claim from size alone.'))
    lines=['# CV controls trên top5 feature', '', 'Giữ nguyên top5 đã chọn; không chọn lại bằng ground truth. Mean-preserving Gaussian loại dịch RGB trung bình của can thiệp trước clipping; bilateral làm mượt nhưng ưu tiên giữ cạnh; top/bottom25percent pixel theo Sobel có cùng số pixel nhưng không có cùng năng lượng can thiệp.', '', 'Loại can thiệp | response trung bình5 feature/cảnh | RMS thay đổi pixel','---|---:|---:']
    for kind,v in summary.items():lines.append(f'{kind} | {v["response"]["mean"]:.5f} | {v["pixel_rms"]["mean"]:.6f}')
    lines += ['', 'Không dùng việc edge_high phản ứng mạnh hơn edge_low để kết luận cạnh quan trọng hơn nếu năng lượng sửa pixel khác nhau. Filecsv có cả response/RMS nhằm quan sát, nhưng chuẩn hóa này không thay thế đối chứng khớp năng lượng trong model phi tuyến.', '', 'Mean-preserving vẫn có thể thay đổi tương phản và cấu trúc, nên nếu ảnh hưởng còn thì chưa thể gọi toàn bộ là semantic understanding. Nó chỉ giúp loại cách giải thích đơn giản rằng mọi thay đổi là do mức sáng trung bình.', '', 'roi_weighted_sum_shift lưu tổng thay đổi RGB có trọng số mask sau clipping. Đây không phải mean đơn giản; không dùng trường này như chứng minh mean sau clipping bằng0.']
    (OUT/'CV_CONTROLS_REPORT.md').write_text('\n'.join(lines)+'\n');print('CONTROL_ANALYSIS_DONE',len(rows))

if __name__=='__main__':run()
