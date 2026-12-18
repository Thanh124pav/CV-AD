"""Session-disjoint prospective expansion stages; immutable snapshot entrypoint."""
import sys,os,time,json,hashlib,itertools,subprocess,traceback,argparse,fcntl
from pathlib import Path
import numpy as np
P=Path('/mnt/data/thanhpv/CV-AD');F=P/'runs/cv_deep_20261209/independent_logs_20261213';DISC=F/'discovery';LEARN=F/'learning';DEV=F/'development_view';OLD=P/'runs/cv_deep_20261209/paper_visual_interactions_20261211';CODE=Path(__file__).resolve().parent

def dump(path,obj):
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def save(path,**values):
 path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
 with path.with_suffix('.partial').open('wb') as h:np.savez_compressed(h,**values)
 path.with_suffix('.partial').replace(path)

def manifest():
 while not (F/'data/manifest.json').exists():time.sleep(5)
 return json.loads((F/'data/manifest.json').read_text())

def view():
 m=manifest();DEV.mkdir(exist_ok=True);(DEV/'data').mkdir(exist_ok=True);rows=[e for e in m['scenes'] if e['split']!='test'];dump(DEV/'data/manifest.json',dict(scenes=rows,logs={l:r for l,r in m['logs'].items() if r!='test'}))
 for name in ['scenes','banks','oracle']:
  path=DEV/name
  if not path.exists() and not path.is_symlink():path.symlink_to(F/name,target_is_directory=True)
 return rows


def worker():
 import torch,paper_cv_worker as w,paper_cv_engine as eng
 w.OUT=F;eng.OUT=F;m=manifest();lock=open(F/'gpu.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(4);model=w.load_model().eval().requires_grad_(False);last=time.time()
 with torch.inference_mode():
  while True:
   made=False;rows=sorted(m['scenes'],key=lambda e:({'train':0,'val':1,'test':2}[e['split']],e['dense5'],e['token']))
   for e in rows:
    dest=F/'scenes'/e['token']
    if (dest/'DONE.json').exists() or not all((P/'data/sensor_blobs'/x).exists() for x in e['images'].values()):continue
    b=w.bank(model,e);w.process(model,e,b,dest);last=time.time();made=True;dump(F/'gpu_status.json',dict(completed=len(list((F/'scenes').glob('*/DONE.json'))),total=len(rows),token=e['token']));break
   if all((F/'scenes'/e['token']/'DONE.json').exists() for e in rows):dump(F/'GPU_DONE.json',dict(scenes=len(rows)));return
   if not made:
    if time.time()-last>14400:raise TimeoutError('No new ready scene4hours; checkpoints retained')
    time.sleep(5)


def oracle(role):
 import paper_cv_oracles as o
 o.OUT=F;o.main(role)


def discovery_metrics(rows):
 import torch
 from patch_interaction_bruteforce import metrics_gpu
 torch.set_num_threads(3);(DISC/'metrics').mkdir(exist_ok=True,parents=True);(DISC/'additive_null/scenes').mkdir(exist_ok=True,parents=True)
 with torch.inference_mode():
  for e in rows:
   token=e['token'];metric=DISC/'metrics'/f'{token}.npz';null=DISC/'additive_null/scenes'/f'{token}.npz'
   if metric.exists() and null.exists():continue
   p=np.load(F/'scenes'/token/'profiles.npz');s=p['scores'];v=p['profiles'];g=np.load(F/'oracle'/e['split']/f'{token}.npz');b=np.load(F/'banks'/f'{token}.npz')
   if not metric.exists():save(metric,profiles=v,common_count=p['common_count'],**metrics_gpu(s,g['oracle'],g['components'],b['sources']))
   if not null.exists():
    take=np.arange(len(v)) if e['dense5'] else np.flatnonzero(np.isin(v,[-1.,0.,1.]).all(1));vs=v[take];lookup={tuple(x):i for i,x in enumerate(v)};add=np.broadcast_to(s[0],(len(take),s.shape[1])).copy()
    for j in range(5):
     for level in np.unique(vs[:,j]):
      if level==0:continue
      single=np.zeros(5);single[j]=level;add[vs[:,j]==level]+=s[lookup[tuple(single)]]-s[0]
    save(null,indices=take,**metrics_gpu(add,g['oracle'],g['components'],b['sources']))
   print('NEW_METRICS',e['split'],token,flush=True)


def label(rows,root):
 import multipatch_labels as ml
 LEARN.mkdir(exist_ok=True);protocol=LEARN/'PROTOCOL.json'
 if not protocol.exists():dump(protocol,dict(parent=str(F/'PRECOMMIT.json'),scope='Fresh session-disjoint expansion, primary labels andCNNdesign fixed before opening newtest. Threshold.005, same label definitions as previous study.'))
 ml.OUT=LEARN;ml.ROOT=root;ml.OLD_DISC=DISC;ml.main()


def prepare_inputs(root):
 import multipatch_images as images
 images.OUT=LEARN;images.ROOT=root;images.main()


def load_data(rows):
 import torch
 mean=torch.tensor([.485,.456,.406]*2,device='cuda')[:,None,None];sd=torch.tensor([.229,.224,.225]*2,device='cuda')[:,None,None];train=[e for e in rows if e['split']=='train'];egos=np.stack([np.load(LEARN/'inputs'/f"{e['token']}.npz")['ego'] for e in train]);mu=egos.mean(0);std=egos.std(0).clip(.1);result=[]
 for e in rows:
  z=np.load(LEARN/'labels'/f"{e['token']}.npz");im=np.load(LEARN/'inputs'/f"{e['token']}.npz");v=z['profiles'];y=z['targets'];metric=np.load(DISC/'metrics'/f"{e['token']}.npz");patch=torch.tensor(im['patches'],device='cuda',dtype=torch.float32)/255;globalim=torch.tensor(im['global_images'],device='cuda',dtype=torch.float32)/255;result.append(dict(**e,patches=(patch-mean)/sd,global_images=(globalim-mean[:3])/sd[:3],geometry=torch.tensor(im['geometry'],device='cuda'),ego=torch.tensor((im['ego']-mu)/std,device='cuda'),v=torch.tensor(v,device='cuda'),y=torch.tensor(np.nan_to_num(y),device='cuda'),mask=torch.tensor(np.isfinite(y),device='cuda'),raw=y,profiles=v,active=z['active_count'],by_order={k:np.flatnonzero(z['active_count']==k) for k in range(1,6)},ternary=np.isin(v,[-1.,0.,1.]).all(1),baseline={k:float(metric[k][0]) for k in ['quality','native','regret','zero']}))
 return result,mu,std


def train():
 rows=view()
 while not all((F/'scenes'/e['token']/'DONE.json').exists() and (F/'oracle'/e['split']/f"{e['token']}.npz").exists() for e in rows):time.sleep(15)
 discovery_metrics(rows);label(rows,DEV);prepare_inputs(DEV)
 import torch,multipatch_rank as rank
 from multipatch_cnn import Model
 torch.set_num_threads(4);data,mu,sd=load_data(rows);trainlogs=list(dict.fromkeys(e['log'] for e in rows if e['split']=='train'));assert len(trainlogs)==200;models=[];seeds=[11,23,47];spec=[('joint30','joint_cnn_mlp',30),('joint100','joint_cnn_mlp',100),('joint200','joint_cnn_mlp',200),('additive200','additive_cnn',200),('dose200','dose_mlp',200)]
 for name,kind,nlogs in spec:
  subset=set(trainlogs[:nlogs]);ds=[e for e in data if e['split']=='val' or e['log'] in subset];tr=[e for e in ds if e['split']=='train' and np.isfinite(e['raw'][0,0])];scale=np.sqrt(np.nanmean(np.stack([np.nanmean(e['raw']**2,axis=0) for e in tr]),axis=0)).clip(.01);scale=torch.tensor(scale,device='cuda',dtype=torch.float32);rank.DEST=LEARN/name;rank.DEST.mkdir(exist_ok=True);results=[]
  for seed in seeds:results.append(rank.fit_rank(kind,seed,ds,scale))
  models.append(dict(name=name,kind=kind,train_logs=sorted(subset),seeds=seeds,path=str(rank.DEST),target_scale=scale.cpu().tolist(),checkpoints=results))
 assert not (F/'TEST_OUTCOME_OPENING.json').exists();selection=dict(primary='joint200',models=models,ego_mean=mu.tolist(),ego_std=sd.tolist(),train_logs=trainlogs,validation_logs=sorted({e['log'] for e in rows if e['split']=='val'}),thresholds=dict(quality=.001,native=-.01,regret=.005,zero=.005),precommit_sha256=hashlib.sha256((F/'PRECOMMIT.json').read_bytes()).hexdigest(),frozen_hgb_source=str(OLD/'selection.json'),frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));dump(F/'selection.json',selection);dump(F/'TRAIN_DONE.json',dict(models=15,train_logs=200,validation_logs=50));print('NEW_TRAIN_DONE',flush=True)


def one_input(e):
 from PIL import Image
 import torch
 p=np.load(F/'scenes'/e['token']/'profiles.npz');regions=json.loads(str(p['top_regions']));cams=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];ims={i:Image.open(P/'data/sensor_blobs'/e['images'][c]).convert('RGB').resize((1148,672)) for i,c in enumerate(cams)};crops=[];geo=[]
 for r in regions:
  x,y=r['x'],r['y'];im=ims[r['camera']];cx=int(np.clip(x-28,0,1036));cy=int(np.clip(y-28,0,560));crops.append(np.concatenate([np.array(im.crop((x,y,x+56,y+56))),np.array(im.crop((cx,cy,cx+112,cy+112)).resize((56,56),Image.Resampling.BILINEAR))],2).transpose(2,0,1));geo.append(np.r_[np.eye(4)[r['camera']],(x+28)/1148,(y+28)/672])
 glob=np.stack([np.array(ims[i].resize((96,56),Image.Resampling.BILINEAR)).transpose(2,0,1) for i in range(4)]);bank=np.load(F/'banks'/f"{e['token']}.npz");return np.stack(crops),glob,np.array(geo,dtype='float32'),bank['ego'][-1].astype('float32'),p


def predictions():
 while not (F/'TRAIN_DONE.json').exists():time.sleep(10)
 import torch,joblib
 from multipatch_cnn import Model,predict
 from paper_cv_features import input_features
 from paper_cv_policy import choose
 selection=json.loads((F/'selection.json').read_text());torch.set_num_threads(3);normal=torch.tensor([.485,.456,.406]*2,device='cuda')[:,None,None];std=torch.tensor([.229,.224,.225]*2,device='cuda')[:,None,None];mu=np.array(selection['ego_mean']);sd=np.array(selection['ego_std']);loaded=[]
 for spec in selection['models']:
  ms=[]
  for seed in spec['seeds']:
   m=Model(spec['kind'],len(mu)).cuda();m.load_state_dict(torch.load(Path(spec['path'])/f"{spec['kind']}_{seed}.pt",map_location='cuda',weights_only=True));ms.append(m.eval())
  loaded.append((spec,ms,torch.tensor(spec['target_scale'],device='cuda',dtype=torch.float32)))
 old=json.loads((OLD/'selection.json').read_text());key=old['selected']['model'];hgb=joblib.load(OLD/'models'/f'{key}.joblib') if key!='identity' else None;pending=[e for e in manifest()['scenes'] if e['split']=='test'];folder=F/'predictions/test';folder.mkdir(exist_ok=True,parents=True)
 with torch.inference_mode():
  while pending:
   made=False
   for e in pending[:]:
    path=folder/f"{e['token']}.npz"
    if path.exists():pending.remove(e);continue
    if not (F/'scenes'/e['token']/'DONE.json').exists():continue
    patches,g,geometry,ego,p=one_input(e);v=p['profiles'];take=np.arange(len(v)) if e['dense5'] else np.flatnonzero(np.isin(v,[-1.,0.,1.]).all(1));v=v[take];d=dict(patches=(torch.tensor(patches,device='cuda',dtype=torch.float32)/255-normal)/std,global_images=(torch.tensor(g,device='cuda',dtype=torch.float32)/255-normal[:3])/std[:3],geometry=torch.tensor(geometry,device='cuda'),ego=torch.tensor((ego-mu)/sd,device='cuda',dtype=torch.float32),v=torch.tensor(v,device='cuda'));ternary=np.isin(v,[-1.,0.,1.]).all(1);methods=['original'];indices=[0];scores=p['scores']
    for spec,models,scale in loaded:
     pred=np.mean([predict(m,d,scale) for m in models],axis=0);allowed=ternary&(pred[:,0]>.001)&(pred[:,3]>=-.01)&(pred[:,4]<=.005)&(pred[:,5]<=.005);i=int(np.argmax(np.where(allowed,pred[:,0],-np.inf))) if allowed.any() else 0;methods.append(spec['name']);indices.append(int(take[i]))
    features=input_features(p);hp=np.mean([[model.predict(features) for model in ms] for ms in hgb],axis=0) if hgb else np.zeros((3,len(features)));i=choose(hp,old['selected']['tau'],old['selected']['regret_limit']) if hgb else 0;methods.append('hgb_frozen');indices.append(i);save(path,methods=np.array(methods),indices=np.array(indices),scores=scores[indices],selection_sha256=np.array(hashlib.sha256((F/'selection.json').read_bytes()).hexdigest()));pending.remove(e);made=True;print('NEW_TEST_FROZEN',e['token'],flush=True)
   if not made:time.sleep(10)
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.npz')};assert len(hashes)==150;dump(F/'TEST_PREDICTIONS_DONE.json',dict(scenes=150,prediction_sha256=hashes,selection_sha256=hashlib.sha256((F/'selection.json').read_bytes()).hexdigest()));print('NEW_TEST_PREDICTIONS_DONE',flush=True)


def final():
 from paper_cv_features import all_metrics
 from patch_interaction_bruteforce import bootstrap
 m=manifest();opening=json.loads((F/'TEST_OUTCOME_OPENING.json').read_text());assert opening['selection_sha256']==hashlib.sha256((F/'selection.json').read_bytes()).hexdigest();records=[]
 for e in m['scenes']:
  if e['split']!='test':continue
  path=F/'predictions/test'/f"{e['token']}.npz";assert opening['prediction_sha256'][path.name]==hashlib.sha256(path.read_bytes()).hexdigest();z=np.load(path);g=np.load(F/'oracle/test'/f"{e['token']}.npz");b=np.load(F/'banks'/f"{e['token']}.npz");metric=all_metrics(z['scores'],g['oracle'],g['components'],b['sources'])
  for i,name in enumerate(z['methods']):records.append(dict(token=e['token'],log=e['log'],session=e['session'],method=str(name),source=e['source_group'],**{key:float(values[i]) for key,values in metric.items()}))
 baseline={r['token']:r for r in records if r['method']=='original'};result={}
 for name in sorted({r['method'] for r in records}):
  rs=[r for r in records if r['method']==name];result[name]={key:bootstrap([r[key]-baseline[r['token']][key] for r in rs],[r['session'] for r in rs]) for key in ['quality','native','ooc','regret','pdms','zero']}
 q=result['joint200']['quality'];r=result['joint200']['regret'];n=result['joint200']['native'];z=result['joint200']['zero'];supported=q['mean'] is not None and q['mean']>=.005 and q['ci95'][0]>0 and r['ci95'][1]<=.005 and n['ci95'][0]>=-.01 and z['ci95'][1]<=.005;dump(F/'RESULTS.json',dict(primary='joint200',supported=bool(supported),contrasts=result,bootstrap_unit='recording session,5000paired resamples seed314',per_scene=records,scope='Fresh recording-session-disjoint confirmation; mixed source officialnavtest plus heldoutnavtrain. Nativecheckpoint pretraining split still unverified. Fixed rankingbank, not closedloop.'))
 lines=['# Mở rộng log độc lập: kết quả','',f'300log mới/900cảnh. PrimaryCNNjoint200: supported={supported}. Bootstrap theo phiên ghi hình, không theo cấu hình.', '', 'Method | quality delta(pp) | CI95%(pp)','---|---:|---']
 for name,metrics in result.items():
  c=metrics['quality'];lines.append(f"{name} | {100*c['mean']:.3f} | [{100*c['ci95'][0]:.3f};{100*c['ci95'][1]:.3f}]" if c['mean'] is not None else f'{name} | not_estimable |')
 (P/'reports/visual_interventions/independent_logs_expansion_results.md').write_text('\n'.join(lines)+'\n');dump(F/'PRIMARY_DONE.json',dict(primary_supported=bool(supported),scenes=900,logs=300));print('NEW_STUDY_DONE',supported,flush=True)


def labels_all():
 rows=manifest()['scenes'];discovery_metrics(rows);label(rows,F)
 import multipatch_pure_order as pure
 pure.OUT=LEARN;pure.ROOT=F;pure.OLD_DISC=DISC;pure.main();dump(F/'ALL_LABELS_DONE.json',dict(scenes=len(rows)))


def pipeline(external_fetch=False):
 F.mkdir(exist_ok=True);lock=open(F/'pipeline.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);jobs={};handles=[]
 def launch(name,mode):
  log=(F/(name+'.log')).open('a',buffering=1);handles.append(log);p=subprocess.Popen([sys.executable,'-u',str(CODE/'independent_run.py'),mode],stdout=log,stderr=subprocess.STDOUT,cwd=P,start_new_session=True);jobs[name]=(p,mode);print('NEW_STAGE_STARTED',name,p.pid,flush=True)
 try:
  if not external_fetch and not (F/'FETCH_DONE.json').exists():launch('fetch','fetch')
  launch('gpu','worker');launch('oracle_trainval','oracle_trainval');launch('learn','train');launch('predict','predict');launch('oracle_test','oracle_test')
  while True:
   states={name:p.poll() for name,(p,_) in jobs.items()};bad={k:v for k,v in states.items() if v not in [None,0]}
   if bad:raise RuntimeError(f'Child failed:{bad}')
   if states.get('oracle_test')==0 and states.get('gpu')==0:
    if not (F/'PRIMARY_DONE.json').exists():final()
    if 'all_labels' not in jobs:launch('all_labels','labels_all')
    if states.get('all_labels')==0:
     dump(F/'STUDY_DONE.json',dict(primary=json.loads((F/'PRIMARY_DONE.json').read_text()),all_labels_complete=True));return
   dump(F/'pipeline_status.json',dict(job=os.environ.get('SLURM_JOB_ID'),process_status=states,completed_scenes=len(list((F/'scenes').glob('*/DONE.json'))),trainval_oracles=len(list((F/'oracle/train').glob('*.npz')))+len(list((F/'oracle/val').glob('*.npz'))),test_predictions=len(list((F/'predictions/test').glob('*.npz'))),test_oracles=len(list((F/'oracle/test').glob('*.npz')))));time.sleep(20)
 except BaseException as exc:
  dump(F/'STUDY_FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc()))
  for p,_ in jobs.values():
   if p.poll() is None:
    try:os.killpg(p.pid,15)
    except ProcessLookupError:pass
  raise
 finally:
  for h in handles:h.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode');parser.add_argument('--external-fetch',action='store_true');args=parser.parse_args()
 if args.mode=='fetch':
  import independent_prepare as prep,paper_cv_prepare as old
  old.OUT=F;old.fetch(prep.reserve_new())
 elif args.mode=='worker':worker()
 elif args.mode.startswith('oracle_'):oracle(args.mode[len('oracle_'):])
 elif args.mode=='train':train()
 elif args.mode=='predict':predictions()
 elif args.mode=='labels_all':labels_all()
 elif args.mode=='pipeline':pipeline(args.external_fetch)
 elif args.mode=='final':final()
 else:raise ValueError(args.mode)
