"""Incremental mechanism report: paired scene/log CIs, diagnostic taxonomy and CV audits.
All old held-out analyses explicitly exploratory. No inference from pair count to N.
"""
from common import *
import collections,argparse
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def estimate(values,logs=None):
 a=np.asarray(values,float);finite=np.isfinite(a);a=a[finite]
 if not len(a):return dict(mean=None,n=0)
 rng=np.random.default_rng(123);boots=a[rng.integers(len(a),size=(2000,len(a)))].mean(-1);result=dict(mean=float(a.mean()),scene_ci=np.percentile(boots,[2.5,97.5]).tolist(),n=len(a))
 if logs is not None:
  logs=np.asarray(logs)[finite];unique=np.unique(logs);sums=np.array([a[logs==l].sum() for l in unique]);counts=np.array([(logs==l).sum() for l in unique]);take=rng.integers(len(unique),size=(2000,len(unique)));lb=sums[take].sum(-1)/counts[take].sum(-1);result['log_ci']=np.percentile(lb,[2.5,97.5]).tolist();result['logs']=len(unique)
 return result

def scene_reduce(records,key,group):
 out=collections.defaultdict(list);info={}
 for x in records:
  if all(x.get(k)==v for k,v in group.items()) and np.isfinite(x.get(key,np.nan)):out[x['token']].append(x[key]);info[x['token']]=x['log']
 tokens=sorted(out);return estimate([np.mean(out[t]) for t in tokens],[info[t] for t in tokens])

def stats_score(s,y,source):
 chosen=int(np.argmax(s));return dict(ooc=pair_accuracy(s,y,source),regret=float(y.max()-y[chosen]),selected=int(chosen))

def interventions():
 output={};records=[];details=[]
 for e in ROWS:
  path=R/'objects'/f"{e['token']}.npz"
  if not path.exists():continue
  z=np.load(path);ids=z['labelled_ids'];y=z['oracle'];source=z['sources'];base=stats_score(z['clean'][ids],y,source)
  for folder,label,variants,control in [('objects','annotation_objects',['relevant_objects_blur','exclusive_objects_blur'],'row_matched_control_blur'),('detections','detected_objects',['critical_detected'],'control'),('token_transport','token_transport',[f'd{d}_{kind}' for d in [3,6,9,12] for kind in ['summary','all_patches','object_patches','control_patches']],None)]:
   path=R/folder/f"{e['token']}.npz"
   if not path.exists():continue
   v=np.load(path)
   for variant in variants:
    if variant not in v.files:continue
    m=stats_score(v[variant][ids],y,source);c=stats_score(v[control][ids],y,source) if control else base
    records.append(dict(token=e['token'],log=e['log'],split=e['split'],family=label,variant=variant,ooc_delta=m['ooc']-c['ooc'],regret_delta=m['regret']-c['regret'],clean_ooc=base['ooc'],edited_ooc=m['ooc'],mask_nonempty=bool(z['masks'][0].sum()>0)))
  # Object interaction covariates for top1 error taxonomy, not inference inputs.
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");sel=base['selected'];near=z['object_distance_proxy'][sel]<2;moving=np.linalg.norm(z['velocity'][:,:2],axis=-1)>.5
  details.append(dict(**e,regret=base['regret'],ooc=base['ooc'],selected_candidate=int(ids[sel]),selected_native_distance=float(z['native_distance'][sel]),selected_zero=bool(np.prod(z['components'][sel,:4])==0),near_objects=int(near.sum()),near_moving=int((near&moving).sum()),projected_objects=len(z['objects']),mask_area=float(z['masks'][0].sum()),ego_speed=float(np.linalg.norm(b['ego'][-1,3:5]))))
 groups=sorted({(x['family'],x['variant']) for x in records})
 for split in ['train','val','test']:
  for family,variant in groups:
   take=[x for x in records if x['split']==split and x['family']==family and x['variant']==variant]
   for subset in ['all','nonempty']:
    rows=[x for x in take if subset=='all' or x['mask_nonempty']]
    output[f'{split}/{family}/{variant}/{subset}']={k:estimate([x[k] for x in rows],[x['log'] for x in rows]) for k in ['ooc_delta','regret_delta']}
 wrong=[]
 for e in ROWS:
  p=R/'objects_pair'/f"{e['token']}.npz"
  if not p.exists():continue
  z=np.load(p)
  if not z['eligible']:continue
  a,b=z['pair_ids'];direction=np.sign(z['pair_oracle'][0]-z['pair_oracle'][1]);clean=(z['clean'][a]-z['clean'][b])*direction
  for edit in ['relevant','exclusive','control']:
   margin=(z[edit][a]-z[edit][b])*direction;wrong.append(dict(token=e['token'],log=e['log'],split=e['split'],edit=edit,aligned_margin_change=float(margin-clean),fixed=float(margin>0),nonempty=bool(z['masks'][1].sum()>0)))
 dump(R/'metrics/intervention_summary.json',output);dump(R/'metrics/intervention_per_scene.json',records);dump(R/'metrics/error_scenes.json',details);dump(R/'metrics/wrong_pair_sensitivity.json',wrong)
 return output,details

def taxonomy():
 target=R/'metrics/error_taxonomy.json'
 if target.exists():return json.loads(target.read_text())
 rng=np.random.default_rng(41);features=[];targets=[];meta=[];strata=collections.defaultdict(list)
 names=['oracle_margin','oracle_mean','native_distance_mean','native_distance_max','trajectory_divergence','same_source','ego_speed','closest_object_min','object_proximity_difference','near_objects_mean','near_moving_mean','projected_object_count','projection_mask_area']
 for e in ROWS:
  path=R/'objects'/f"{e['token']}.npz"
  if not path.exists():continue
  z=np.load(path);b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");ids=z['labelled_ids'];y=z['oracle'];s=z['clean'][ids];src=z['sources'];i,j=np.triu_indices(len(ids),1);dy=abs(y[i]-y[j]);ok=(dy>1e-6)&(src[i]!='native')&(src[j]!='native');i=i[ok];j=j[ok];dy=dy[ok];err=((s[i]-s[j])*(y[i]-y[j])<0).astype(float);distance=z['native_distance'];distmean=(distance[i]+distance[j])/2
  for field,value,bins in [('oracle_margin',dy,[0,.01,.05,.2,.5,1.01]),('native_distance',distmean,[0,.25,1,2,5,np.inf])]:
   for lo,hi in zip(bins[:-1],bins[1:]):
    take=(value>=lo)&(value<hi)
    if take.any():strata[f"{e['split']}/{field}/{lo}:{hi}"].append(dict(token=e['token'],log=e['log'],error=float(err[take].mean()),pairs=int(take.sum())))
  comp=z['components'];different=(comp[i,:4]!=comp[j,:4]).any(-1)
  for group,take in [('multiplicative_difference',different),('same_multiplicative',~different)]:
   if take.any():strata[f"{e['split']}/component/{group}"].append(dict(token=e['token'],log=e['log'],error=float(err[take].mean()),pairs=int(take.sum())))
  take=rng.choice(len(i),min(2048,len(i)),replace=False);i=i[take];j=j[take];dy=dy[take];er=err[take];tr=b['trajectories'][ids,:,:2];d=z['object_distance_proxy'];near=(d<2).sum(-1);moving=np.linalg.norm(z['velocity'][:,:2],axis=-1)>.5;nearmoving=((d<2)&moving[None]).sum(-1);closest=d.min(-1) if d.shape[1] else np.full(len(y),100.)
  f=np.stack([dy,(y[i]+y[j])/2,(distance[i]+distance[j])/2,np.maximum(distance[i],distance[j]),np.linalg.norm(tr[i]-tr[j],axis=-1).mean(-1),(src[i]==src[j]).astype(float),np.full(len(i),np.linalg.norm(b['ego'][-1,3:5])),np.minimum(closest[i],closest[j]),abs(closest[i]-closest[j]),(near[i]+near[j])/2,(nearmoving[i]+nearmoving[j])/2,np.full(len(i),len(z['objects'])),np.full(len(i),z['masks'][0].sum())],-1)
  features.append(f);targets.extend(er.tolist());meta.extend([e]*len(i))
 if not features:return {}
 x=np.nan_to_num(np.concatenate(features));y=np.asarray(targets);train=np.array([e['split']=='train' for e in meta]);test=np.array([e['split']=='test' for e in meta]);models={}
 for label,ncols in [('difficulty_novelty_controls',7),('plus_object_geometry_motion',len(names))]:
  model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,C=.1));model.fit(x[train,:ncols],y[train]);pred=model.predict_proba(x[test,:ncols])[:,1];models[label]=dict(test_pair_auc=float(roc_auc_score(y[test],pred)),coefficients=dict(zip(names[:ncols],model[-1].coef_[0].tolist())),scope='Diagnostic predictive association; oracle margin/mean are retrospective controls, not deployable input. Pairs correlated within scene; AUC is descriptive.')
 summary={k:dict(error=estimate([v['error'] for v in rows],[v['log'] for v in rows]),pairs=sum(v['pairs'] for v in rows)) for k,rows in strata.items()};result=dict(strata=summary,predictability=models,features=names,sampled_pairs=len(y));dump(target,result);return result

def models_summary():
 records=[]
 for pattern in ['dec_*.json','spatial_*.json','rep_*.json','summary_*.json','control_*.json','temporal_*.json']:
  for path in (R/'metrics').glob(pattern):
   if path.stem.endswith('_progress'):continue
   try:v=json.loads(path.read_text())
   except Exception:continue
   if 'selections' not in v:continue
   for sel,rows in v['selections'].items():
    group={}
    for split in ['train','val','test']:
     take=[r for r in rows if r['split']==split]
     group[split]={k:estimate([x[k] for x in take],[x['log'] for x in take]) for k in ['ooc','native','regret','zero']}
    records.append(dict(name=path.stem,selection=sel,config=v['config'],metrics=group,seconds=v.get('seconds'),params=v.get('params',v.get('trainable_parameters'))))
 dump(R/'metrics/model_summary.json',records);return records

def report():
 inter,details=interventions();tax=taxonomy();models=models_summary();corr=[]
 from controlled_contrasts import calculate
 contrasts=calculate(models,estimate)
 if (R/'metrics/correspondence.json').exists():
  records=json.loads((R/'metrics/correspondence.json').read_text())
  for mode in ['cross_view','temporal','temporal_hungarian']:
   for d in [3,6,9,12]:
    stat=scene_reduce(records,'correct',dict(mode=mode,depth=d,split='test',gallery='all'));corr.append(dict(mode=mode,depth=d,**stat))
 dump(R/'metrics/correspondence_summary.json',corr)
 lines=['# Phân tích cơ chế CV — đang cập nhật',f'Cập nhật UTC: {time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())}', '', '**Phạm vi:** test cũ đã mở, mọi kết quả dưới đây là exploratory. Không dùng test để fit/chọn cấu hình. Annotation-assisted ROI matching không phải detector hay dense tracking benchmark. Mask/activation edits với clean labels đo sensitivity, không đo counterfactual correctness.', '', '## Điểm quan trọng trong đường đi feature', 'Audit runtime xác nhận DrivoR lấy 16 summary tokens/camera, qua neck, làm memory cho scorer. Patch probes trước đây không trực tiếp đo cùng feature mà scorer nhận. Can thiệp patch ở block cuối phải có tác động bằng 0 (negative control cấu trúc). So sánh patch và summary replacement ở block sớm hơn để kiểm tra truyền bằng chứng.', '', '## CV correspondence theo depth', '| Tác vụ (box annotation) | Depth | Accuracy trung bình theo scene | Scene CI | Số scene |','|---|---:|---:|---|---:|']
 for x in corr:
  if x.get('mean') is not None:lines.append(f"| {x['mode']} | {x['depth']} | {x['mean']*100:.2f}% | {[round(a*100,2) for a in x['scene_ci']]} | {x['n']} |")
 lines+=['','Không đồng nhất appearance recovery với semantics hoặc ranking. Cross-view retrieval còn thấp và phụ thuộc GT ROI/amodal projection; cần đối chiếu projection, size, distance và class-matched negatives. Chỉ có 3 old test logs.','', '## Can thiệp object và token (test cũ)', '| Can thiệp − control | Δ OOC (điểm %) | Scene CI | N |','|---|---:|---|---:|']
 for key,v in inter.items():
  if not key.startswith('test/') or not key.endswith('/all'):continue
  a=v['ooc_delta']
  if a.get('mean') is not None:lines.append(f"| {key} | {100*a['mean']:.2f} | {[round(x*100,2) for x in a['scene_ci']]} | {a['n']} |")
 lines+=['', 'Object relevance dùng constant-velocity proximity proxy, không phải oracle collision. Các scene mask rỗng được giữ trong số liệu all; số liệu nonempty riêng có trong JSON. Không suy luận object absence từ việc mask rỗng.', '', '## Lỗi theo margin, novelty và thành phần metric', '| Nhóm | Error rate | Scene CI | N scene |','|---|---:|---|---:|']
 for key,v in tax.get('strata',{}).items():
  if not key.startswith('test/'):continue
  a=v['error'];lines.append(f"| {key} | {100*a['mean']:.2f}% | {[round(x*100,2) for x in a['scene_ci']]} | {a['n']} |")
 lines+=['','## Readout, capacity, loss và adaptation','Cả checkpoint accuracy và regret được chọn bằng validation. Bảng dưới chọn theo validation regret trong mỗi nhóm, chưa áp gate bảo toàn native/OOC; không được tự coi các hàng này là online improvements.', '', '| Nhóm | Cấu hình chọn bằng val | Val regret | Test regret | Test OOC | Test zero-multiplier |','|---|---|---:|---:|---:|---:|']
 groups=collections.defaultdict(list)
 for x in models:
  c=x['config'];family=(x['name'].split('_')[0]+'/'+c['model']+'/'+c['objective']) if 'model' in c else ('spatial/'+c['mode']+'/'+c['objective']) if x['name'].startswith('spatial') else (x['name'].split('_')[0]+'/'+c['mode']+'/'+c['objective']);groups[family].append(x)
 for family,rows in sorted(groups.items()):
  good=[x for x in rows if x['metrics']['val']['regret']['mean'] is not None]
  if not good:continue
  x=min(good,key=lambda x:x['metrics']['val']['regret']['mean']);v=x['metrics']['val'];t=x['metrics']['test'];lines.append(f"| {family} | {x['name']} ({x['selection']}) | {100*v['regret']['mean']:.2f} | {100*t['regret']['mean']:.2f} | {100*t['ooc']['mean']:.2f}% | {100*t['zero']['mean']:.2f}% |")
 lines+=['','## So sánh giữ nguyên các yếu tố còn lại','Mỗi hàng dùng checkpoint chọn theo validation regret, ghép cùng seed và hyperparameter. Delta = cấu hình sau − trước. Trung bình seeds trong từng scene trước bootstrap; CI theo log không bao gồm bất định do training seed. Chỉ bảng rút gọn đủ 3 seeds; toàn bộ so sánh nằm trong controlled_contrasts.json.','', '| Thay đổi | Controls | Seeds | Δ Val OOC (pp) | Δ Test OOC (pp) | Δ Test regret (pp) | Test log CI OOC |','|---|---|---|---:|---:|---:|---|']
 for x in contrasts:
  c=x['controls']
  if x['n_seeds']<3 or c.get('objective','pair')!='pair' or c.get('width',128)!=128:continue
  if x['contrast']=='summary backbone depth' and c.get('depth')!=4:continue
  if x['contrast']=='decoder depth' and c.get('model')!='drivor':continue
  v=x['splits']['val']['delta'];t=x['splits']['test']['delta'];o=t['ooc'];r=t['regret']
  if o.get('mean') is None:continue
  desc=str({k:v for k,v in c.items() if k in ['model','depth','width','objective','mode','backbone_depth']})
  lines.append(f"| {x['contrast']}: {x['reference']} → {x['intervention']} | {desc} | {x['seeds']} | {100*v['ooc']['mean']:.2f} | {100*o['mean']:.2f} | {100*r['mean']:.2f} | {[round(a*100,2) for a in o.get('log_ci',[])]} |")
 riskpath=R/'metrics/risk_calibration_diagnosis.json'
 if riskpath.exists():
  risk=json.loads(riskpath.read_text())['summary'];lines+=['','## Confidence trong scorer làm đảo ranking ở đâu?','Risk strength λ chỉ thay hệ số của log confidence NOC/DAC/DDC; giữ nguyên backbone và sáu đầu ra. λ = 0.1 được chọn bằng validation với gate OOC/native/regret cho nhánh xác nhận. Các test cũ dưới đây chỉ hỗ trợ chẩn đoán.','', '| Split | λ | OOC (%) | Native (%) | Regret (pp) | Zero multiplier (%) |','|---|---:|---:|---:|---:|---:|']
  for split in ['val','test']:
   for strength in [0,.1,.25,.5,1,2]:
    z=risk[f'{split}/risk_strength_{strength}'];lines.append(f"| {split} | {strength} | {100*z['ooc']['mean']:.2f} | {100*z['native']['mean']:.2f} | {100*z['regret']['mean']:.2f} | {100*z['zero']['mean']:.2f} |")
  flip=risk['test/risk_strength_1']['safe_errors_risk_flip_fraction']['mean'];lines += ['',f"Trong các cặp mà oracle xác nhận cả hai trajectory đều fully valid, {100*flip:.2f}% lỗi ranking có thứ tự TTC/progress/comfort đúng nhưng bị các term risk confidence đảo ngược. Đây là diagnostic dùng oracle, chưa phải quy tắc inference. Bỏ hoàn toàn risk có thể tăng ranking nhưng làm tăng zero-multiplier trên validation; không chọn λ=0 theo test."]
 statepath=R/'durable_state.json'
 if statepath.exists():
  state=json.loads(statepath.read_text());lines+=['','## Trạng thái thực thi',f"Slurm {state.get('slurm_job')}.{state.get('slurm_step')}; heartbeat {state.get('heartbeat_utc')}. Lịch xác nhận fresh logs lúc 13:05 UTC; allocation hết 13:24:04 UTC. Trạng thái chi tiết: durable_state.json."]
 from cv_extensions import render
 lines+=render(estimate)
 lines+=['',f"Completed model configurations: {len(set(x['name'] for x in models))}. ROI probes saved separately in metrics/probe_*.json, with predictions and checkpoints.", '', '## Cách diễn giải fail', '- Patch semantics/correspondence tốt nhưng summary intervention khác patch intervention: xem xét khâu truyền/compress evidence, không tự quy lỗi backbone.', '- Head capacity hoặc convergence sửa được lỗi với feature cố định: bằng chứng cho readout/optimization bottleneck, chưa phải representation formation.', '- Thay objective/checkpoint giảm regret mà pair accuracy không tăng: mục tiêu huấn luyện/selection không khớp top-1.', '- Auxiliary CV loss cải thiện probe nhưng không cải thiện ranking: information recoverability chưa đủ; cần kiểm tra utilization.', '- LoRA + auxiliary CV cải thiện cả val ranking/regret và fresh logs: hỗ trợ khả năng sửa bằng representation adaptation, cần kiểm soát extra supervision và nhiều seeds.', '', '## Artifacts', 'PLAN.md; configs/queue.json; queue_state.json; objects/; objects_pair/; detections/; token_transport/; metrics/; checkpoints/; fresh/. Resource utilization in resource_usage.csv when monitor is active.']
 reportpath=R/'INSIGHTS.md';tmp=reportpath.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(reportpath)
 # Compact scientific summary figure, independent of future training selection.
 if corr:
  fig,axs=plt.subplots(1,2,figsize=(10,4))
  for mode in ['cross_view','temporal','temporal_hungarian']:
   a=[x for x in corr if x['mode']==mode and x.get('mean') is not None]
   axs[0].plot([x['depth'] for x in a],[100*x['mean'] for x in a],marker='o',label=mode)
  axs[0].set(xlabel='ViT block',ylabel='Scene-mean association accuracy (%)');axs[0].legend(fontsize=7)
  for key,label in [('test/oracle_margin/','Oracle margin')]:
   a=[(k,v) for k,v in tax.get('strata',{}).items() if k.startswith(key)];axs[1].bar(range(len(a)),[v['error']['mean']*100 for k,v in a]);axs[1].set_xticks(range(len(a)),[k.split('/')[-1] for k,v in a],rotation=25);axs[1].set(xlabel=label,ylabel='OOC ranking error (%)')
  fig.tight_layout();fig.savefig(R/'figures/cv_depth_error_taxonomy.png',dpi=150);plt.close(fig)
 print('REPORT_UPDATED',len(models),'selected checkpoints',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');a=p.parse_args()
 while True:
  try:report()
  except Exception:
   import traceback;traceback.print_exc()
  if not a.watch or time.time()>float(os.environ.get('CV_DEADLINE','0'))+900:break
  time.sleep(90)
