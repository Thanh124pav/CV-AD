"""Read-only final metrics, mechanism audit and concise Vietnamese report."""
from late_layer_interventions import *
while not (OUT/'DONE.json').exists():time.sleep(5)
report(final=True)
z=json.loads((OUT/'metrics.json').read_text());sel=json.loads((OUT/'selection.json').read_text());paired=json.loads((OUT/'SELECTED_TEST_PAIRED.json').read_text());audit={}
for split in ['val','test']:
 rows=[e for e in ROWS if e['split']==split]
 for l in [9,10,11,12]:
  ds=[]
  for e in rows:
   with np.load(OUT/f"{e['token']}.npz") as a:ds.append(float(abs(a[f'gain_critical_l{l}_a2.0_p0.25']-a['clean']).max()))
  audit[f'{split}/gain_l{l}']=dict(mean_max_score_delta=float(np.mean(ds)),max_score_delta=float(max(ds)))
dump(OUT/'MECHANISM_AUDIT.json',audit)
lines=['# Kết quả lặp layer và khuếch đại patch — hai phương án độc lập','', 'DrivoR gốc,12 layer; quét layer9–12. Giữ nguyên trọng số,577 candidate/context, candidate generator và oracle.29 cảnh validation chọn cấu hình;39 cảnh test cũ dùng đánh giá. Tập test này đã dùng trong các nghiên cứu trước, nên đây là đánh giá development, chưa phải benchmark độc lập mới.','', 'Patch quan trọng: abs(activation × gradient) cộng theo kênh, từ margin giữa hai candidate được scorer hiện tại xếp đầu. Không dùng oracle/ảnh tương lai để tạo mask. Chọn riêng10/25/50% patch mỗi camera; hệ số1.25/1.5/2.0. Random17/random29 cùng số patch và toàn bộ patch là đối chứng. Không có cấu hình vừa lặp vừa khuếch đại.','', '| Cấu hình | Valid-only OOC accuracy | OOC accuracy | Top1 regret |','|---|---:|---:|---:|']
for method in ['clean']+[f'repeat_l{l}' for l in [9,10,11,12]]+[sel['selected']['amplification']]:
 v=z['summary']['test/'+method];lines.append(f'| {method} | {100*v["quality"]:.2f}% | {100*v["ooc"]:.2f}% | {v["regret"]:.4f} |')
lines+=['', 'Lựa chọn validation: '+json.dumps(sel['selected'],ensure_ascii=False), '', '## So sánh đã chọn trên test','']
for k,stats in paired.items():
 q=stats['quality'];r=stats['regret'];lines.append(f'- {k}: quality Δ={100*q["delta"]:+.3f} điểm%, CI95% [{100*q["ci95"][0]:+.3f}, {100*q["ci95"][1]:+.3f}]; regret Δ={r["delta"]:+.5f}, CI95% [{r["ci95"][0]:+.5f}, {r["ci95"][1]:+.5f}].')
lines+=['', 'CI bootstrap4000 toàn log (chỉ3 log test); không coi mọi cặp trajectory độc lập. Valid-only OOC loại cả hai tập native và cặp oracle bằng nhau. Mức cải thiện thực dụng tham chiếu+2điểm% và regret không xấu hơn.','', '## Cơ chế kiến trúc','', 'Sau layer12, chỉ sửa patch không thể truyền sang scene token scorer đọc, vì không còn attention: clean và gain phải trùng. Sau layer11, attention layer12 nhận LayerNorm theo token nên nhân toàn bộ vector patch bằng số dương gần như bị triệt tiêu (khác biệt epsilon/số học nhỏ). Sau layer9/10 vẫn có các cập nhật residual và attention kế tiếp để thay đổi truyền sang scene token. Cơ chế này chỉ áp dụng phép nhân vô hướng lên vector patch của kiến trúc hiện tại; không khẳng định mọi kiểu tăng cường đều vô hiệu.','', 'Lặp layer áp dụng block_l lần thứ hai lên toàn bộ chuỗi gồm scene/prefix/patch rồi đi tiếp l+1. Đây là thêm phép biến đổi với trọng số chia sẻ, không bảo đảm thêm thông tin thị giác. Hiệu quả ranking và regret trong bảng là phép kiểm chứng thực tế.','', 'Raw outputs: mỗi token.npz; mọi depth/dose: REPORT.md, metrics.json; protocol.json, selection.json, SELECTED_TEST_PAIRED.json, MECHANISM_AUDIT.json.']
(OUT/'KET_QUA.md').write_text('\n'.join(lines)+'\n');print('LATE_LAYER_FINAL_REPORT_DONE',flush=True)
