from common import *
def render(estimate):
 lines=[];p=R/'metrics/geometry_controls.json'
 if p.exists():
  z=json.loads(p.read_text());lines+=['','## Appearance và hình học box','Các probe ridge dùng cùng train/val/test và chọn alpha theo validation cho từng task. Box là annotation chiếu amodal, không phải output detector. Các MAE dưới đây là trung bình theo scene.','', '| Input | Val distance MAE (m) | Test distance MAE (m) | Test balanced class accuracy |','|---|---:|---:|---:|']
  for x in z['results']:
   v=x['metrics']['val'];t=x['metrics']['test'];lines.append(f"| {x['input']} | {v['distance_mae']['mean']:.2f} | {t['distance_mae']['mean']:.2f} | {100*t['balanced_accuracy']:.2f}% |")
  lines+=['','Feature block 12 + hình học giảm MAE test khoảng cách so với geometry-only. Xem paired scene/log CI trong geometry_controls.json. Geometry-only đã mạnh: probe cũ có MAE cao chưa chứng minh backbone mất depth. Class accuracy cũng phụ thuộc tín hiệu box/camera; không đồng nhất với object detection mAP.']
 paths=sorted((R/'metrics').glob('adapted_cv_rep_*.json'))
 if paths:
  lines+=['','## Auxiliary CV loss: raw feature hay projector?','Checkpoint cố định theo validation regret. Raw ROI extraction được kiểm tra khớp cache frozen trước khi đo adapted model. So sánh projector có thêm tham số/supervision; không dùng riêng nó để tuyên bố raw representation tốt hơn.','', '| Model | Raw cross-view test (%) | Δ raw vs frozen (pp) | Learned projector (%) |','|---|---:|---:|---:|']
  for path in paths:
   z=json.loads(path.read_text());raw=z['raw']['summary']['test/cross_view/all'];delta=z['raw']['paired_vs_frozen']['test/cross_view/all'];proj=z.get('learned_projector',{}).get('summary',{}).get('test/cross_view/all',{}).get('mean');pv='—' if proj is None else f'{100*proj:.2f}'
   if raw.get('mean') is not None:lines.append(f"| {path.stem.removeprefix('adapted_cv_')} | {100*raw['mean']:.2f} | {100*delta['mean']:.2f} | {pv} |")
  lines+=['','Đối chiếu thêm matched LoRA vs auxiliary-LoRA trong controlled_contrasts.json. Một seed chưa đủ để quy nguyên nhân cho auxiliary loss. Không dùng các kết quả CV này để fit trên test.']
 records=[];counts=dict(eligible_scenes=0,valid_pairs=0,invalid_pairs=0)
 bytoken={e['token']:e for e in ROWS}
 for path in (R/'attribution').glob('*.npz'):
  if path.stem not in bytoken:continue
  try:
   z=np.load(path)
   if not bool(z['eligible']):continue
   counts['eligible_scenes']+=1;e=bytoken[path.stem]
   for label in ['wrong','correct_margin_novelty_matched']:
    if label+'_valid_completeness' not in z.files:continue
    valid=bool(z[label+'_valid_completeness']);counts['valid_pairs' if valid else 'invalid_pairs']+=1
    if not valid:continue
    m=z[label+'_deletion_margins'];records.append(dict(token=e['token'],log=e['log'],split=e['split'],pair=label,steps=int(z[label+'_steps']),top_minus_random_aligned_margin=float(m[1]-m[2])))
  except (OSError,ValueError,KeyError):continue
 if counts['eligible_scenes']:
  summary={}
  for split in ['val','test']:
   for label in ['wrong','correct_margin_novelty_matched']:
    take=[x for x in records if x['split']==split and x['pair']==label];summary[f'{split}/{label}']=estimate([x['top_minus_random_aligned_margin'] for x in take],[x['log'] for x in take])
  dump(R/'metrics/attribution_quality_summary.json',dict(counts=counts,summary=summary,per_scene=records,scope='Only pairs passing abs completeness <= .05 + .1*abs(score_delta); deletion uses blurred baseline and current clean labels as sensitivity, not physical counterfactual.'))
  lines+=['','## Độ tin cậy attribution',f"{counts['eligible_scenes']} scene eligible; {counts['valid_pairs']} pair đạt completeness, {counts['invalid_pairs']} pair chưa đạt. Heatmap không đạt bị loại khỏi thống kê diễn giải. Tối đa 256 integration steps; threshold abs error ≤ 0.05 + 0.1×abs(score delta).",'Deletion so top 10% attribution với mask ngẫu nhiên cùng hàng/diện tích. Đây là sensitivity của scorer, không phải correctness trên cảnh can thiệp. Kết quả và CIs trong attribution_quality_summary.json.']
 lines+=['','## Giới hạn convergence','Các sweep cũ ghi epochs=480 vẫn có early stopping patience=40; không thể coi là đã chạy đủ 480 epochs. Chưa dùng các cấu hình này để kết luận đã loại trừ lỗi optimization.']
 return lines
