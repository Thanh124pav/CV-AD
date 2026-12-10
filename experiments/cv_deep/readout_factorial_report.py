"""Paired post-training readout report; do not treat nested seeds as scene samples."""
from common import *
from report import estimate
import collections

def aggregate(rows,fields):
 per=collections.defaultdict(lambda:collections.defaultdict(list));logs={}
 for r in rows:
  logs[r['token']]=r['log']
  for key in fields:
   if np.isfinite(r[key]):per[r['token']][key].append(r[key])
 return {key:estimate([np.mean(v[key]) for v in per.values() if v[key]],[logs[t] for t,v in per.items() if v[key]]) for key in fields}

def run():
 entries=[]
 for path in (R/'metrics').glob('rehead_*.json'):
  v=json.loads(path.read_text());entries.append(v)
 swaps=[json.loads(p.read_text()) for p in sorted((R/'metrics').glob('head_swap_s*.json'))];lines=['# Tách lỗi feature, head và co-adaptation',f"UTC: {time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())}",'','Old splits exploratory. Adapter checkpoint chọn theo validation regret trước khi cache. Cache phải replay source joint-head scores. Cùng feature cache cho 2×2 swap và mọi refit. Swap giữa hai mô hình có distribution shift, nên không đủ để kết luận head nào kém nếu đứng riêng.','',f'Completed frozen-head refits: {len(entries)}/36; completed adapter-seed swaps: {len(swaps)}/3.','', '## Hoán đổi feature × head','Các hàng dùng head inference float32 để giữ cùng precision; diagonal là control cho refit. Mỗi seed được trung bình trong scene trước bootstrap.','', '| Split | Feature | Head | Adapter seeds | OOC (%) | Regret (pp) | Zero (%) |','|---|---|---|---|---:|---:|---:|']
 for split in ['val','test']:
  for featuremode in ['lora','lora_matching']:
   for headmode in ['lora','lora_matching']:
    rows=[r for swap in swaps for r in swap['records'] if r['split']==split and r['feature']==f"rep_{featuremode}_pair_s{swap['adapter_seed']}" and r['head']==f"rep_{headmode}_pair_s{swap['adapter_seed']}"]
    if not rows:continue
    m=aggregate(rows,['ooc','regret','zero']);lines.append(f"| {split} | {featuremode} | {headmode} | {[s['adapter_seed'] for s in swaps]} | {100*m['ooc']['mean']:.2f} | {100*m['regret']['mean']:.2f} | {100*m['zero']['mean']:.2f} |")
 comparisons=[]
 for objective in ['pair','hardtop']:
  lookup={(v['config']['adapter_mode'],v['config']['adapter_seed'],v['config']['seed']):v for v in entries if v['config']['objective']==objective}
  pairs=[(adapter_seed,head_seed) for adapter_seed in [2,3,5] for head_seed in [2,3,5] if all((mode,adapter_seed,head_seed) in lookup for mode in ['lora','lora_matching'])]
  for split in ['train','val','test']:
   rows=[]
   for adapter_seed,head_seed in pairs:
    a={x['token']:x for x in lookup[('lora',adapter_seed,head_seed)]['selections']['regret'] if x['split']==split};b={x['token']:x for x in lookup[('lora_matching',adapter_seed,head_seed)]['selections']['regret'] if x['split']==split}
    for token in a.keys()&b.keys():rows.append(dict(token=token,log=a[token]['log'],adapter_seed=adapter_seed,head_seed=head_seed,**{k:b[token][k]-a[token][k] for k in ['ooc','native','regret','zero']}))
   if rows:comparisons.append(dict(objective=objective,split=split,adapter_seeds=sorted({s for s,h in pairs}),head_seeds=sorted({h for s,h in pairs}),matched_seed_pairs=pairs,delta=aggregate(rows,['ooc','native','regret','zero'])))
 lines+=['','## Cùng readout procedure, matching features so với plain features','Cùng Head128/loss/LR/split; adapter seed và refit seed đều được ghép. Checkpoint chọn theo validation regret. CI dưới đây là uncertainty theo scene/log, chưa bao gồm training-seed uncertainty.','', '| Objective | Split | Adapter seeds | Matched seed pairs | Δ OOC (pp) | Δ Regret (pp) | Regret log CI (pp) |','|---|---|---|---:|---:|---:|---|']
 for x in comparisons:
  m=x['delta'];r=m['regret'];lines.append(f"| {x['objective']} | {x['split']} | {x['adapter_seeds']} | {len(x['matched_seed_pairs'])} | {100*m['ooc']['mean']:.2f} | {100*r['mean']:.2f} | {[round(100*v,2) for v in r.get('log_ci',[])]} |")
 lines+=['','## Cách phân biệt nguyên nhân','- Refit trên feature cố định sửa ranking: thông tin hữu ích còn recoverable ở scorer features; head/optimization/co-adaptation cần xem xét.', '- Matching features chỉ cải thiện CV probes nhưng không cải thiện cùng readout: auxiliary identity objective có thể không cung cấp đúng thông tin trajectory quality.', '- Chỉ cross-head swap kém: có thể do distribution shift, không tự kết luận backbone/head kém.', '- Refit khác joint training về batch size, optimization budget và feature stationarity. Đây là phép thử recoverability sau training, không phải so sánh budget ngang bằng với joint training.', '- Không promote theo test. Các refit đủ điều kiện được chọn bằng validation và xác nhận cùng các family khác lúc 13:05 UTC.']
 dump(R/'metrics/readout_factorial_summary.json',dict(completed_refits=len(entries),swaps=len(swaps),comparisons=comparisons,scope='Nested adapter/readout seeds averaged per scene. All old-test results exploratory. Full refit procedure frozen per representation; joint-v-refit training budgets differ.'))
 tmp=R/'READOUT_FACTORIAL.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'READOUT_FACTORIAL.md');print('READOUT_FACTORIAL_UPDATED',len(entries),len(swaps),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);previous=None
 while True:
  fingerprint=(len(list((R/'metrics').glob('rehead_*.json'))),len(list((R/'metrics').glob('head_swap_s*.json'))))
  if fingerprint!=previous:run();previous=fingerprint
  if time.time()>float(os.environ['CV_DEADLINE'])+600:break
  time.sleep(60)
