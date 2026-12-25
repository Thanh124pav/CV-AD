"""Post-run diagnostics: validity/quality strata, score transport and inference examples."""
from late_layer_followup import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def analyze():
 while not (OUT/'DONE.json').exists():time.sleep(5)
 z=json.loads((OUT/'metrics.json').read_text());groups=z['summary'];selection=json.loads((OUT/'selection.json').read_text())['selected'];contrasts=json.loads((OUT/'paired.json').read_text());rows=[];examples=[];transport=[]
 entries=[(None,e) for e in ROWS if e['split']=='test']
 for root in [R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()]:entries += [(root,dict(e,split='replication')) for e in json.loads((root/'data/manifest.json').read_text())['scenes']]
 selected={'clean'}
 for a in selection.values():
  for method in [a['diagnostic_best']]+([a['gated_best']] if a['gated_best'] else []):selected.update([method,*references(method)])
 for root,e in entries:
  b,keep,y,c=labels(e,root);p=OUT/e['split']/f"{e['token']}.npz";a=np.load(p);base=a['clean'][keep];oo=~np.isin(b['sources'][keep],['native','gtrs_native_top64']);valid=np.prod(c[:,:4],axis=1)==1;i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];ok=(abs(dy)>1e-6)&oo[i]&oo[j];labelledtop2=np.argsort(-base,kind='stable')[:2];ta,tb=labelledtop2;true_sign=np.sign(y[ta]-y[tb]);oldmargin=base[ta]-base[tb]
  masks={'one_valid_other_not':ok&(valid[i]!=valid[j]),'both_valid':ok&valid[i]&valid[j],'both_valid_tiny_margin':ok&valid[i]&valid[j]&(abs(dy)<.05),'both_valid_larger_margin':ok&valid[i]&valid[j]&(abs(dy)>=.05)}
  for method in sorted(selected):
   if method not in a.files:continue
   s=a[method][keep];ds=s[i]-s[j]
   for group,mask in masks.items():
    if mask.any():rows.append(dict(token=e['token'],log=e['log'],split=e['split'],method=method,group=group,accuracy=float(np.where(abs(ds[mask])<1e-8,.5,ds[mask]*dy[mask]>0).mean()),pairs=int(mask.sum())))
   if method!='clean':
    oldreg=y.max()-y[base.argmax()];newreg=y.max()-y[s.argmax()];examples.append(dict(token=e['token'],log=e['log'],split=e['split'],method=method,baseline_selected=int(keep[base.argmax()]),edited_selected=int(keep[s.argmax()]),old_regret=float(oldreg),new_regret=float(newreg),regret_delta=float(newreg-oldreg),old_selected_valid=bool(valid[base.argmax()]),edited_selected_valid=bool(valid[s.argmax()]),initial_labelled_top2_correct=bool(true_sign>0),top2_oracle_tied=bool(true_sign==0),clean_top2_margin=float(oldmargin),top2_margin_change=float((s[ta]-s[tb])-oldmargin)))
  if root is None:
   for l in [9,10,11,12]:
    key=f'value_grad_l{l}_a2.0_p0.25';delta=a[key]-a['clean'];transport.append(dict(token=e['token'],log=e['log'],layer=l,max_score_delta=float(abs(delta).max()),rms_score_delta=float(np.sqrt(np.mean(delta**2))),saliency_sum=float(a[f'saliency_l{l}'].sum())))
 strata={}
 for split in ['test','replication']:
  for method in selected:
   for group in masks:
    subset=[r for r in rows if r['split']==split and r['method']==method and r['group']==group]
    if subset:strata[f'{split}/{method}/{group}']=dict(accuracy=float(np.mean([r['accuracy'] for r in subset])),scenes=len(subset),logs=len({r['log'] for r in subset}),pairs=sum(r['pairs'] for r in subset))
 dump(OUT/'STRATA.json',dict(summary=strata,per_scene=rows));dump(OUT/'CASES.json',examples);dump(OUT/'TRANSPORT.json',dict(per_scene=transport,by_layer={str(l):dict(mean_max_score_delta=float(np.mean([r['max_score_delta'] for r in transport if r['layer']==l])),mean_rms_score_delta=float(np.mean([r['rms_score_delta'] for r in transport if r['layer']==l]))) for l in [9,10,11,12]}))
 # Curves are old-development-test diagnostics; selected-layer conclusions use paired log CIs.
 fig,ax=plt.subplots(1,3,figsize=(15,4));betas=[.05,.1,.25,.5,1.];alphas=[.75,1.25,1.5,2.];base=groups['test/clean']['quality']
 for layer in [9,10,11,12]:
  ax[0].plot(betas,[100*(groups[f'test/recur_all_l{layer}_b{b}']['quality']-base) for b in betas],marker='o',label=f'layer {layer}')
  for panel,kind in [(1,'grad'),(2,'geometry')]:ax[panel].plot(alphas,[100*(groups[f'test/value_{kind}_l{layer}_a{a}_p0.25']['quality']-base) for a in alphas],marker='o',label=f'layer {layer}')
 for panel,title,xlabel in [(0,'Residual recurrence, all tokens','Residual gate beta'),(1,'Patch V gain: gradient top25%','V multiplier alpha'),(2,'Patch V gain: corridor top25%','V multiplier alpha')]:
  ax[panel].axhline(0,color='black',lw=.8);ax[panel].set(title=title,xlabel=xlabel,ylabel='Valid-only OOC accuracy change (pp)');ax[panel].legend();ax[panel].grid(alpha=.2)
 fig.suptitle('Exploratory old-test curves (39 scenes / 3 logs); selection uses separate validation');fig.tight_layout();folder=OUT/'figures';folder.mkdir(exist_ok=True);fig.savefig(folder/'depth_dose_curves.png',dpi=160);fig.savefig(folder/'depth_dose_curves.svg');plt.close(fig)
 lines=['# Vòng tiếp theo: lặp layer có gate và khuếch đại patch sau LayerNorm','', 'Hai phương án kiểm tra độc lập; original DrivoR frozen, bank/context577 giữ nguyên. Validation29scene chọn từng nhánh; test cũ39scene và replication103scene/14log. Nhãn14log đã đọc trong nghiên cứu trước nên không gọi là test mới khóa kín. Không fit model và không chọn lại theo replication.','', '## Cách sửa phép thử trước','', '- Recurrence: thêm beta×(block_l(x_l)−x_l) thay vì buộc nhận toàn bộ output lặp. Quét beta0.05/0.1/0.25/0.5/1 ở layer9–12, tách all/scene/patch; random residual cùng norm từng token và cùng phạm vi token là đối chứng.','- Patch enhancement: nhân V của selected patch sau LayerNorm, giữ Q/K và prefix V. Attention vẫn hoạt động bình thường, nên tránh việc nhân vector patch rồi bị LayerNorm xóa biên độ. Không lặp block trong nhánh này.','- Hai importance proxies: gradient V theo margin hai candidate scorer xếp đầu; projection corridor của8candidate scorer xếp đầu, không oracle. Top10/25% mỗi camera; alpha1.25/1.5/2.0; alpha0.75 là suppression control, không được chọn làm amplification. Có low-gradient, random17/29 và all-patch controls.','- Primary diagnostic chọn quality accuracy bằng validation; joint gate cần+2điểm% quality, native không giảm quá1điểm%, regret không xấu hơn. Có thể báo diagnostic best dù không qua gate, nhưng không gọi nó thành công.','', '## Cấu hình được chọn','']
 for arm,q in selection.items():lines.append(f'- {arm}: diagnostic best `{q["diagnostic_best"]}`; joint gate: {q["passed_joint_gate"]}; gated best: {q["gated_best"]}.')
 lines+=['','| Phương pháp | Split | Quality accuracy | OOC accuracy | Top1 regret ×100 |','|---|---|---:|---:|---:|']
 for split in ['val','test','replication']:
  for method in ['clean']+[v['diagnostic_best'] for v in selection.values()]:
   q=groups[f'{split}/{method}'];lines.append(f'| {method} | {split} | {100*q["quality"]:.2f}% | {100*q["ooc"]:.2f}% | {100*q["regret"]:.2f} |')
 lines+=['','## Cải thiện hay làm hỏng ở đâu?','']
 for arm,q in selection.items():
  method=q['diagnostic_best']
  for split in ['test','replication']:
   contrast=contrasts[f'{split}/{method}_vs_clean'];v=contrast['quality'];r=contrast['regret'];lines.append(f'- {arm}/{split}: quality Δ{100*v["delta"]:+.3f}điểm%, log CI95%[{100*v["ci95"][0]:+.3f}, {100*v["ci95"][1]:+.3f}]; regret Δ{100*r["delta"]:+.3f}điểmPDMS, CI[{100*r["ci95"][0]:+.3f}, {100*r["ci95"][1]:+.3f}].')
   for group in ['one_valid_other_not','both_valid_tiny_margin','both_valid_larger_margin']:
    k=f'{split}/{method}/{group}';bk=f'{split}/clean/{group}'
    if k in strata and bk in strata:lines.append(f'  - {group}: baseline {100*strata[bk]["accuracy"]:.2f}% → {100*strata[k]["accuracy"]:.2f}% ({strata[k]["scenes"]}scene).')
   subset=[r for r in examples if r['split']==split and r['method']==method];worse=sum(r['regret_delta']>.01 for r in subset);better=sum(r['regret_delta']<-.01 for r in subset);lines.append(f'  - Scene top1 tốt hơn trên1điểmPDMS: {better}/{len(subset)}; xấu hơn trên1điểm: {worse}/{len(subset)}. Không đánh đồng pair gain với cải thiện mọi scene.')
 lines+=['','## Đường truyền tín hiệu','']
 for layer in [9,10,11,12]:
  rowsl=[r for r in transport if r['layer']==layer];lines.append(f'- V gain layer{layer}, alpha2/top25%: mean max score change={np.mean([r["max_score_delta"] for r in rowsl]):.6f}.')
 lines+=['','So với scalar amplification sau layer12 ở vòng trước có score delta0, V edit trước attention có đường truyền trực tiếp đến scene tokens. Điều này xác nhận phép can thiệp mới còn hiệu lực; không tự chứng minh ranking sẽ tốt hơn. Các invariant beta0/alpha1 và clean replay đều được assert khi chạy.','', 'Gradient saliency dựa trên quyết định hiện tại nên có thể nhấn mạnh quyết định vốn sai; geometry cũng là proxy. Random-control deltas nằm trong paired.json/REPORT.md. Nếu critical không hơn random hoặc regret tăng, không quy thành “thiếu thông tin ảnh”; xem lại target importance và cách tổng hợp điểm.','', 'Từng case được lưu trong CASES.json: top1 cũ/mới, validity, oracle regret và margin hai candidate được scorer xếp đầu. STRATA.json tách feasibility, quality và margin; TRANSPORT.json kiểm tra can thiệp có truyền tới scorer. Các nhóm này là retrospective diagnostics, không dùng oracle để tạo mask hay chọn cấu hình.','', '![Depth/dose curves](figures/depth_dose_curves.png)','', 'Giới hạn: frozen checkpoint; các cohort đã từng được phân tích; test cũ chỉ3log; uncertainty bootstrap trên log, không xem từng candidate pair độc lập. Raw single-stage PDMS, không EPDMS/real-world safety benchmark.']
 (OUT/'KET_QUA.md').write_text('\n'.join(lines)+'\n');dump(OUT/'ANALYSIS_DONE.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),cases=len(examples),strata=len(strata)));print('FOLLOWUP_ANALYSIS_DONE',len(examples),flush=True)
if __name__=='__main__':analyze()
