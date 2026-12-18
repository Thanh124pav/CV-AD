"""CV improvement versus ranking utility; oracle strata are retrospective diagnostics.
No fresh labels. Seed means inside scene before scene/log bootstrap.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from common import *
from report import estimate
from scipy.stats import spearmanr
import collections

def ranking_strata():
 records=[];coupling=[]
 for seed in [2,3,5]:
  plain=R/'metrics'/f'rep_lora_pair_s{seed}.json'
  if not plain.exists():continue
  a=json.loads(plain.read_text());pa=np.load(plain.with_name(plain.stem+'_regret_pred.npz'))['score'];am={x['token']:x for x in a['selections']['regret']}
  for mode in ['lora_semantic','lora_matching','lora_both']:
   path=R/'metrics'/f'rep_{mode}_pair_s{seed}.json'
   if not path.exists():continue
   v=json.loads(path.read_text());pb=np.load(path.with_name(path.stem+'_regret_pred.npz'))['score'];bm={x['token']:x for x in v['selections']['regret']}
   for n,e in enumerate(ROWS):
    z=np.load(R/'objects'/f"{e['token']}.npz");y=z['oracle'];src=z['sources'];i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];margin=abs(dy);valid=(src[i]!='native')&(src[j]!='native')&(margin>1e-6)
    if not valid.any():continue
    def accuracy(scores):
     ds=scores[i]-scores[j];return np.where(abs(ds)<1e-8,.5,ds*dy>0).astype(float)
    delta=accuracy(pb[n])-accuracy(pa[n]);safe=np.prod(z['components'][:,:4],axis=-1)==1;distance=z['object_distance_proxy'];moving=np.linalg.norm(z['velocity'][:,:2],axis=-1)>.5;near=distance<2
    has_near=near.any(-1);has_moving=(near&moving[None]).any(-1);conflicting=(near[i]!=near[j]).any(-1)
    groups={
     'feasibility/both_fully_valid':safe[i]&safe[j],
     'feasibility/different_validity':safe[i]!=safe[j],
     'feasibility/both_invalid':~safe[i]&~safe[j],
     'interaction/no_near_objects':~has_near[i]&~has_near[j],
     'interaction/near_stationary_only':(has_near[i]|has_near[j])&~has_moving[i]&~has_moving[j],
     'interaction/near_moving':has_moving[i]|has_moving[j],
     'interaction/conflicting_proximity':conflicting}
    for lo,hi in [(0,.01),(.01,.05),(.05,.2),(.2,.5),(.5,1.01)]:groups[f'margin/{lo}:{hi}']=(margin>=lo)&(margin<hi)
    for group,take in groups.items():
     take=take&valid
     if take.any():records.append(dict(token=e['token'],log=e['log'],split=e['split'],seed=seed,mode=mode,group=group,delta_ooc=float(delta[take].mean()),pairs=int(take.sum())))
   ac=R/'metrics'/f'adapted_cv_rep_lora_pair_s{seed}.json';bc=R/'metrics'/f'adapted_cv_rep_{mode}_pair_s{seed}.json'
   if ac.exists() and bc.exists():
    ac=json.loads(ac.read_text());bc=json.loads(bc.read_text());lookup={(x['token'],x['mode'],x['gallery']):x for x in ac['raw']['per_scene']}
    for row in bc['raw']['per_scene']:
     key=(row['token'],row['mode'],row['gallery'])
     if key not in lookup:continue
     t=row['token'];coupling.append(dict(token=t,log=row['log'],split=row['split'],seed=seed,mode=mode,cv_task=row['mode'],gallery=row['gallery'],delta_cv=row['accuracy']-lookup[key]['accuracy'],delta_ooc=bm[t]['ooc']-am[t]['ooc'],delta_regret=bm[t]['regret']-am[t]['regret']))
 summary={};associations={}
 for mode in ['lora_semantic','lora_matching','lora_both']:
  for split in ['val','test']:
   for group in sorted({x['group'] for x in records}):
    rows=[x for x in records if x['mode']==mode and x['split']==split and x['group']==group];per=collections.defaultdict(list);logs={}
    for x in rows:per[x['token']].append(x['delta_ooc']);logs[x['token']]=x['log']
    summary[f'{mode}/{split}/{group}']=dict(seeds=sorted({x['seed'] for x in rows}),delta_ooc=estimate([np.mean(x) for x in per.values()],[logs[t] for t in per]))
   rows=[x for x in coupling if x['mode']==mode and x['split']==split and x['cv_task']=='cross_view' and x['gallery']=='all'];per=collections.defaultdict(list);logs={}
   for x in rows:per[x['token']].append(x);logs[x['token']]=x['log']
   mean=[{k:float(np.mean([x[k] for x in rows])) for k in ['delta_cv','delta_ooc','delta_regret']} for rows in per.values()]
   if mean:
    def correlation(metric):
     cv=np.array([x['delta_cv'] for x in mean]);rank=np.array([x[metric] for x in mean]);keep=np.isfinite(cv)&np.isfinite(rank)
     if keep.sum()<3 or np.ptp(cv[keep])==0 or np.ptp(rank[keep])==0:return None
     return float(spearmanr(cv[keep],rank[keep]).statistic)
    associations[f'{mode}/{split}']=dict(scenes=len(mean),finite_ooc_scenes=int(sum(np.isfinite(x['delta_ooc']) for x in mean)),logs=len(set(logs.values())),seeds=sorted({x['seed'] for x in rows}),delta_cv=estimate([x['delta_cv'] for x in mean],[logs[t] for t in per]),spearman_cv_ooc=correlation('delta_ooc'),spearman_cv_regret=correlation('delta_regret'))
 return dict(summary=summary,associations=associations,per_scene=records,coupling=coupling,scope='Auxiliary minus plain LoRA, same seed/LR/loss/regret-selected checkpoint. Old splits exploratory; log CI conditional on training seeds, not a training-seed CI. Proximity uses constant-velocity GT annotation proxy, not collision ground truth. Correlations descriptive, no causal claim.')

def attribution_regions():
 records=[];meta={e['token']:e for e in ROWS}
 for path in (R/'attribution').glob('*.npz'):
  if path.stem not in meta:continue
  z=np.load(path)
  if not z['eligible']:continue
  e=meta[path.stem];objects=np.load(R/'objects'/f"{e['token']}.npz");ids=objects['labelled_ids'];pairlabels=list(z['pair_labels']);rng=np.random.default_rng(71)
  for k,label in enumerate(pairlabels):
   if label+'_valid_completeness' not in z.files or not z[label+'_valid_completeness']:continue
   a,b=[int(np.where(ids==idx)[0][0]) for idx in z['pair_ids'][k]];critical=(objects['object_distance_proxy'][a]<2)|(objects['object_distance_proxy'][b]<2);mask=np.zeros((4,12,21),bool)
   for row in objects['objects']:
    if not critical[int(row[0])]:continue
    lo=np.maximum(np.floor(row[2:4]/[1148,672]*[21,12]).astype(int),0);hi=np.minimum(np.ceil(row[4:6]/[1148,672]*[21,12]).astype(int),[21,12]);mask[int(row[1]),lo[1]:hi[1],lo[0]:hi[0]]=True
   if not mask.any():continue
   attr=z[label+'_attribution'].astype(float);attr/=max(attr.sum(),1e-12);fraction=float(attr[mask].sum());random=[]
   for repeat in range(64):
    control=np.zeros_like(mask)
    for cam in range(4):
     for y in range(12):control[cam,y]=mask[cam,y,rng.permutation(21)]
    random.append(float(attr[control].sum()))
   records.append(dict(token=e['token'],log=e['log'],split=e['split'],pair=str(label),critical_area=float(mask.mean()),critical_attribution_fraction=fraction,row_control_fraction=float(np.mean(random)),excess_fraction=fraction-float(np.mean(random)),oracle_margin=float(abs(z['oracle_pair_margin'][k])),pair_covariates=z['pair_covariates'][k].tolist()))
 summary={};paired=[]
 for e in ROWS:
  a=[x for x in records if x['token']==e['token'] and x['pair']=='wrong'];b=[x for x in records if x['token']==e['token'] and x['pair']=='correct_margin_novelty_matched']
  if a and b:
   diff=abs(np.array(a[0]['pair_covariates'])-np.array(b[0]['pair_covariates']));paired.append(dict(token=e['token'],log=e['log'],split=e['split'],close_covariates=bool(diff[0]<=.05 and diff[1]<=.5),close_covariates_and_area=bool(diff[0]<=.05 and diff[1]<=.5 and abs(a[0]['critical_area']-b[0]['critical_area'])<=.02),delta_wrong_minus_correct=a[0]['excess_fraction']-b[0]['excess_fraction']))
 for split in ['val','test']:
  for label in ['wrong','correct_margin_novelty_matched']:
   take=[x for x in records if x['split']==split and x['pair']==label];summary[f'{split}/{label}']=estimate([x['excess_fraction'] for x in take],[x['log'] for x in take])
  for filterkey in ['close_covariates','close_covariates_and_area']:
   take=[x for x in paired if x['split']==split and x[filterkey]];summary[f'{split}/paired_{filterkey}_wrong_minus_correct']=estimate([x['delta_wrong_minus_correct'] for x in take],[x['log'] for x in take])
 return dict(summary=summary,per_pair=records,paired=paired,scope='Only IG pairs passing completeness. Critical object mask derived from each actual IG pair, not original top1 pair. Annotation constant-velocity proximity and amodal projection. Row/area matched random controls, 64 repeats. Close matching: oracle margin diff <= .05, mean native-distance diff <= .5. Additional area-controlled comparison requires critical-mask fraction difference <= .02. Absolute attribution relative to blur baseline is sensitivity, not semantic attention or physical counterfactual correctness.')

def run():
 a=ranking_strata();b=attribution_regions();dump(R/'metrics/vision_rank_coupling.json',a);dump(R/'metrics/attribution_regions.json',b)
 lines=['# Visual evidence và lỗi ranking',f"Cập nhật UTC: {time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())}",'','Old test exploratory, chỉ 3 log; mọi checkpoint chọn theo validation. Auxiliary so với plain LoRA phải ghép cùng seed. CI theo log điều kiện trên số seed hiện có; 2–3 log cho CI rất thô, 1 log không đủ để ước lượng biến thiên giữa log. Tương quan lọc các scene có ranking không xác định vì mọi oracle score bằng nhau.','', '## CV gain có đi cùng ranking gain?','Tương quan Spearman là mô tả theo scene, không phải causal attribution. Không diễn giải p-value như independent object/pair samples.','', '| Auxiliary | Split | Seeds | Scenes | Δ raw CV (pp) | Corr(CV gain, OOC gain) | Corr(CV gain, regret delta) |','|---|---|---|---:|---:|---:|---:|']
 def fmt(x):return '—' if x is None or not np.isfinite(x) else f'{x:.3f}'
 for key,v in a['associations'].items():lines.append(f"| {key.split('/')[0]} | {key.split('/')[1]} | {v['seeds']} | {v['scenes']} | {100*v['delta_cv']['mean']:.2f} | {fmt(v['spearman_cv_ooc'])} | {fmt(v['spearman_cv_regret'])} |")
 lines+=['','## Matching auxiliary giúp nhóm pair nào?','Delta là accuracy auxiliary − plain LoRA; average seeds trong từng scene trước bootstrap. Near-object/moving là annotation diagnostic, không phải input deployable.','', '| Split / nhóm | Seeds | N scene / log | Δ OOC (pp) | Log CI (pp) |','|---|---|---:|---:|---|']
 for key,v in a['summary'].items():
  if not key.startswith('lora_matching/'):continue
  s=v['delta_ooc']
  if s.get('mean') is not None:lines.append(f"| {key.removeprefix('lora_matching/')} | {v['seeds']} | {s['n']} / {s.get('logs',0)} | {100*s['mean']:.2f} | {[round(100*x,2) for x in s.get('log_ci',[])] if s.get('logs',0)>=2 else 'không đủ log'} |")
 lines+=['','## Scorer nhạy với đúng vùng object liên quan trajectory pair không?','IG chỉ giữ các pair đạt completeness. Critical masks dựng riêng cho chính hai trajectories của từng IG pair; control có cùng hàng/diện tích. Excess = attribution fraction trong mask − trung bình 64 row controls. Đây là sensitivity, không phải attention/correctness.','', '| Split / pair | N / log | Excess fraction | Log CI |','|---|---:|---:|---|']
 for key,s in b['summary'].items():
  if s.get('mean') is not None:lines.append(f"| {key} | {s['n']} / {s.get('logs',0)} | {s['mean']:.4f} | {[round(v,4) for v in s.get('log_ci',[])] if s.get('logs',0)>=2 else 'không đủ log'} |")
 lines+=['','Đối chiếu với feature-path audit: summary tokens có tác động mạnh, nhưng chất lượng appearance, phân bổ sensitivity và cách tổng hợp confidence là ba khâu khác nhau. Các strata/correlation giúp định vị giả thuyết; chưa tự chứng minh nguyên nhân.']
 tmp=R/'VISION_RANK_COUPLING.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(R/'VISION_RANK_COUPLING.md');print('VISION_RANK_COUPLING_UPDATED',len(a['per_scene']),len(b['per_pair']),flush=True)
if __name__=='__main__':
 torch.set_num_threads(1);last=None
 while True:
  fingerprint=(len(list((R/'metrics').glob('rep_*_pair_s*.json'))),len(list((R/'metrics').glob('adapted_cv_rep_*.json'))),len(list((R/'attribution').glob('*.npz'))))
  if fingerprint!=last:run();last=fingerprint
  if time.time()>float(os.environ['CV_DEADLINE'])+600:break
  time.sleep(60)
