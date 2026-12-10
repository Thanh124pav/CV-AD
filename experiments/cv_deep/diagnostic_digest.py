"""Small live interpretation of actual fixed-budget convergence and KLT drift controls."""
from common import *
from report import estimate
import collections

def run():
 lines=['# CV diagnostics: convergence và tracking',f"Cập nhật UTC {time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())}",'','Test cũ chỉ có 3 log, exploratory. Checkpoint chọn theo validation regret; mọi seed đều được giữ.']
 models={}
 for depth in [1,4]:
  for seed in [2,3,5]:
   for epochs in [160,480]:
    p=R/'metrics'/f'dec_drivor_fixedbudget_d{depth}_w128_pair_s{seed}_e{epochs}.json'
    if p.exists():models[(depth,seed,epochs)]=json.loads(p.read_text())
 lines+=['','## Optimization budget thực sự',f"Hoàn thành {len(models)}/12 cấu hình. Cùng head128/pair loss/LR/seed; patience=1000, nên không early stop trước budget. Cấu hình chưa chạy đủ epochs bị loại khỏi bảng so sánh.",'','| Decoder depth | Epochs | Seeds | Train regret (pp) | Val OOC (%) | Val regret (pp) | Test OOC (%) | Test regret (pp) |','|---|---:|---|---:|---:|---:|---:|---:|']
 for depth in [1,4]:
  for epochs in [160,480]:
   take=[(seed,models[(depth,seed,epochs)]) for seed in [2,3,5] if (depth,seed,epochs) in models and models[(depth,seed,epochs)]['epochs_run']==epochs]
   if not take:continue
   def metric(split,key):
    per=[]
    for seed,v in take:
     values=[x[key] for x in v['selections']['regret'] if x['split']==split];per.append(np.nanmean(values))
    return 100*float(np.mean(per))
   lines.append(f"| {depth} | {epochs} | {[s for s,v in take]} | {metric('train','regret'):.2f} | {metric('val','ooc'):.2f} | {metric('val','regret'):.2f} | {metric('test','ooc'):.2f} | {metric('test','regret'):.2f} |")
 comparisons=[]
 for depth in [1,4]:
  pairs=[seed for seed in [2,3,5] if all((depth,seed,e) in models and models[(depth,seed,e)]['epochs_run']==e for e in [160,480])]
  if not pairs:continue
  for split in ['val','test']:
   per=collections.defaultdict(lambda:collections.defaultdict(list));logs={}
   for seed in pairs:
    a={x['token']:x for x in models[(depth,seed,160)]['selections']['regret'] if x['split']==split};b={x['token']:x for x in models[(depth,seed,480)]['selections']['regret'] if x['split']==split}
    for token in a.keys()&b.keys():
     logs[token]=a[token]['log']
     for metric in ['ooc','native','regret','zero']:
      delta=b[token][metric]-a[token][metric]
      if np.isfinite(delta):per[token][metric].append(delta)
   delta={k:estimate([np.mean(v[k]) for v in per.values() if v[k]],[logs[t] for t,v in per.items() if v[k]]) for k in ['ooc','native','regret','zero']};comparisons.append(dict(depth=depth,split=split,seeds=pairs,delta=delta));o=delta['ooc'];r=delta['regret'];lines.append(f"Depth {depth}, {split}, seeds={pairs}: 480−160 epochs: Δ OOC {100*o['mean']:+.2f} pp; Δ regret {100*r['mean']:+.2f} pp; regret log CI {[round(100*v,2) for v in r.get('log_ci',[])]}.")
 dump(R/'metrics/fixed_budget_summary.json',dict(completed=len(models),comparisons=comparisons,scope='Same seed/head/loss/LR; checkpoint selection on val regret; seeds averaged per scene before CI. Condition on complete fixed budgets only.'))
 lines+=['','Thêm epochs chỉ kiểm tra optimization budget trong kiến trúc và LR này. Không cải thiện với budget lớn chưa loại trừ mọi khả năng tối ưu khác.']
 p=R/'metrics/klt_tracking_summary.json'
 if p.exists():
  z=json.loads(p.read_text());lines+=['','## Detector-seeded visual tracking','Faster R-CNN seeds → KLT backward qua 3 bước (0.5/1.0/1.5s), forward/backward check, RANSAC similarity hoặc median-translation fallback. GT track dùng riêng để chấm. Control giữ nguyên box hiện tại trong ảnh quá khứ; track thất bại được tính IoU=0. Box GT là amodal, không phải visible-box MOT ground truth.','', '| Split | History | Track valid | IoU (scene mean) | Δ IoU vs hold | GT IoU≥0.5 |','|---|---:|---:|---:|---:|']
  for key,v in z['summary'].items():
   val=lambda field: '—' if v[field].get('mean') is None else f"{v[field]['mean']:.3f}"
   lines.append(f"| {key.split('/')[0]} | {int(key.split('_')[-1])*.5:.1f}s | {val('valid_fraction')} | {val('iou')} | {val('delta_iou_vs_hold')} | {val('iou_ge_05')} |")
  records=z['records'];matched=sum(x['gt_matched'] for x in records);lines+=['',f"Tổng propagated rows {len(records)}; có projected GT match để chấm {matched}. Khả năng sống của keypoints không đồng nghĩa track đúng object. GT-matched subset có selection bias về detection/localization; không gọi các số này là HOTA/IDF1."]
  strata={}
  for label,low,high in [('small',0,1024),('medium',1024,4096),('large',4096,float('inf'))]:
   rows=[x for x in records if x['split']=='test' and x['step']==3 and x['gt_matched'] and low<=x['initial_area_px']<high];per=collections.defaultdict(list);logs={}
   for x in rows:per[x['token']].append(x['iou']-x['hold_box_iou']);logs[x['token']]=x['log']
   stat=estimate([np.mean(v) for v in per.values()],[logs[t] for t in per]);strata[label]=dict(rows=len(rows),delta_iou_vs_hold=stat)
  dump(R/'metrics/klt_tracking_strata.json',dict(test_step3_box_area=strata))
  lines+=['','Chi tiết theo kích thước box ở klt_tracking_strata.json. Motion nhỏ/box ít texture, occlusion và amodal localization là các nguyên nhân cần xét khi flow readout không cải thiện top-1; association này chưa phải chứng minh nhân quả cho ranking.']
 else:lines+=['','## Detector-seeded visual tracking','KLT đang chạy; giữ lại từng scene để resume.']
 tmp=R/'CV_DIAGNOSTICS.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'CV_DIAGNOSTICS.md');print('DIAGNOSTIC_DIGEST_UPDATED',len(models),flush=True)
if __name__=='__main__':
 while True:
  run()
  if time.time()>float(os.environ['CV_DEADLINE'])+600:break
  time.sleep(60)
