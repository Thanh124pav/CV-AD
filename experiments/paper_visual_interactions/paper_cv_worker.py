"""Resumable exhaustive localization, multiscale and multilevel5-feature GPU study."""
from paper_cv_engine import *
from build_bank import generate
import pickle,fcntl
LEVELS=np.array([-1.,-.5,0.,.5,1.])

def profiles():
 values={tuple([0.]*5)}
 values.update(itertools.product([-1.,0.,1.],repeat=5))
 for a,b,c in itertools.product(range(5),repeat=3):values.add(tuple(LEVELS[(a+t*b+t*t*c)%5] for t in range(5)))
 return np.array([tuple([0.]*5)]+sorted(values-{tuple([0.]*5)}),dtype='float32')

def save_npz(path,**data):
 path.parent.mkdir(exist_ok=True,parents=True)
 with path.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,**data)
 path.with_suffix('.partial').replace(path)

def bank(model,e):
 dest=OUT/'banks'/f"{e['token']}.npz"
 if dest.exists():return np.load(dest)
 import navsim
 official=str(P/'NAVSIM-official/navsim')
 if official not in navsim.__path__:navsim.__path__.append(official)
 from navsim.common.dataclasses import Scene,SensorConfig
 frames=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'));i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],P/'data/sensor_blobs',4,10,SensorConfig.build_no_sensors());inp=scene.get_agent_input();ego=np.stack([np.r_[s.ego_pose,s.ego_velocity,s.ego_acceleration,s.driving_command] for s in inp.ego_statuses]).astype('float32');image,ks,rts=image_input(e);tr,src,gens,dist,taps,score,extra=generate(model,image,torch.tensor(ego,device='cuda')[None]);data=dict(trajectories=tr.cpu().numpy(),sources=src,generation=gens,ego=ego,baseline=score(tr[None])[0].cpu().numpy(),ks=ks,rts=rts)
 for k,v in extra.items():data[k]=v.cpu().numpy()
 save_npz(dest,**data);print('PAPER_BANK',e['split'],e['token'],len(tr),flush=True);return np.load(dest)

def spatial(eng,side,target,amounts):
 if target.exists():return np.load(target)
 regions=full_grid(side);scores=[eng.clean];heads=[eng.cleanlogit[eng.ids]];potential=[];indices=[];tic=time.time()
 for i,r in enumerate(regions):
  vals=[];ind=[]
  for amount in amounts:
   s,c=eng.edit([r],[amount]);ind.append(len(scores));scores.append(s);heads.append(c[eng.ids]);vals.append(eng.response(s))
  potential.append(float(np.mean(vals)));indices.append(ind)
  if (i+1)%250==0:print('PAPER_SPATIAL',eng.e['token'],side,i+1,len(regions),round(time.time()-tic,1),flush=True)
 save_npz(target,regions=np.array(json.dumps(regions)),scores=np.array(scores),head_logits_diverse=np.array(heads),potential=np.array(potential),indices=np.array(indices),amounts=np.array(amounts),diverse_ids=eng.ids,normalization=np.array(eng.scale));return np.load(target)

def process(model,e,b,dest):
 marker=dest/'DONE.json'
 if marker.exists():return
 dest.mkdir(exist_ok=True,parents=True);eng=Engine(model,e,b);tic=time.time();s56=spatial(eng,56,dest/'spatial56.npz',[-.5,.5]);regions=json.loads(str(s56['regions']));take=disjoint_pick(regions,s56['potential']);top=[regions[i] for i in take]
 # Local28/14 refinement around all5 high windows, plus globally exhaustive
 # smaller grids on the preselected dense subsets, not outcome-selected cases.
 if e.get('dense5'):spatial(eng,28,dest/'spatial28.npz',[-.5])
 if e.get('full14'):spatial(eng,14,dest/'spatial14.npz',[-.5])
 profile_path=dest/'profiles.npz'
 if not profile_path.exists():
  common=profiles();extra=np.array([v for v in itertools.product(LEVELS,repeat=5) if tuple(v) not in {tuple(x) for x in common}],dtype='float32') if e.get('dense5') else np.empty((0,5),dtype='float32');allprofiles=np.concatenate([common,extra]);ss=[];cc=[]
  for j,vis in enumerate(allprofiles):
   s,c=eng.edit(top,vis.tolist());ss.append(s);cc.append(c)
   if (j+1)%250==0:print('PAPER_PROFILE',e['split'],e['token'],j+1,len(allprofiles),flush=True)
  # Features known at inference: appearance, pose, image-response potential.
  current_rgb=eng.rgb[0].cpu().numpy();roi=[]
  for r in top:
   rgb=current_rgb[r['camera'],:,r['y']:r['y']+56,r['x']:r['x']+56];gray=.299*rgb[0]+.587*rgb[1]+.114*rgb[2];roi.extend([*rgb.mean((1,2)),*rgb.std((1,2)),float(abs(np.diff(gray,axis=0)).mean()+abs(np.diff(gray,axis=1)).mean()),r['camera']/3,r['x']/1148,r['y']/672])
  descriptor=np.r_[b['ego'][-1],np.percentile(s56['potential'],[0,25,50,75,90,99,100]),np.array(s56['potential'])[take],roi,current_rgb.mean((1,2,3)),current_rgb.std((1,2,3))].astype('float32')
  save_npz(profile_path,profiles=allprofiles,common_count=np.array(len(common)),scores=np.array(ss),logits=np.array(cc),top_regions=np.array(json.dumps(top)),top_spatial_indices=np.array(take),descriptor=descriptor,baseline=eng.clean,baseline_logits=eng.cleanlogit,diverse_ids=eng.ids,normalization=np.array(eng.scale),trajectory_sha256=np.array(hashlib.sha256(b['trajectories'].tobytes()).hexdigest()))
 # Scalar dose curves and28/14center scale controls at each chosen feature.
 control=dest/'scale_controls.npz'
 if not control.exists():
  sc=[];cl=[];metadata=[]
  for fi,r in enumerate(top):
   for side in [14,28,56]:
    rr=dict(r,x=r['x']+(56-side)//2,y=r['y']+(56-side)//2,side=side)
    for amount in [-1.,-.5,-.25,.25,.5,1.]:
     s,c=eng.edit([rr],[amount]);sc.append(s);cl.append(c);metadata.append(dict(feature=fi,side=side,visibility=amount))
  save_npz(control,scores=np.array(sc),logits=np.array(cl),metadata=np.array(json.dumps(metadata)))
 # Matched random5 location control for the same image, no label selection.
 randfile=dest/'random_profiles.npz'
 if not randfile.exists():
  randompot=np.random.default_rng(int(hashlib.sha256(e['token'].encode()).hexdigest()[:8],16)).random(len(regions));rand=[regions[i] for i in disjoint_pick(regions,randompot)];chosen=profiles();ss=[];cc=[]
  for vis in chosen:
   s,c=eng.edit(rand,vis.tolist());ss.append(s);cc.append(c)
  save_npz(randfile,regions=np.array(json.dumps(rand)),profiles=chosen,scores=np.array(ss),logits=np.array(cc))
 noop,_=eng.edit([],[]);assert np.array_equal(noop,eng.clean);dump(marker,dict(token=e['token'],split=e['split'],seconds=time.time()-tic,measured_profiles=len(np.load(profile_path)['profiles']),full56_windows=1008,factorization_error=eng.factorization_error,exact_noop=True));eng.close();print('PAPER_SCENE_DONE',e['split'],e['token'],round(time.time()-tic,1),flush=True)

@torch.inference_mode()
def main():
 OUT.mkdir(exist_ok=True);lock=open(OUT/'gpu.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);torch.set_num_threads(4);model=load_model().eval().requires_grad_(False);manifest=OUT/'data/manifest.json';last_progress=time.time()
 from decision_confidence_interventions import cohort
 pilots=cohort()[:2]
 # Regression/smoke controls have their own namespace and never enter primary
 # train/val/test totals. Use them while fresh observations are streaming.
 while True:
  made=False
  if manifest.exists():
   rows=json.loads(manifest.read_text())['scenes'];rows=sorted(rows,key=lambda e:({'train':0,'val':1,'test':2}[e['split']],e.get('dense5',False),e['token']))
   for e in rows:
    dest=OUT/'scenes'/e['token']
    if (dest/'DONE.json').exists() or not all((P/'data/sensor_blobs'/x).is_file() for x in e['images'].values()):continue
    b=bank(model,e);process(model,e,b,dest);made=True;last_progress=time.time();completed=len(list((OUT/'scenes').glob('*/DONE.json')));dump(OUT/'gpu_status.json',dict(completed=completed,total=len(rows),token=e['token'],split=e['split']));break
   if all((OUT/'scenes'/e['token']/'DONE.json').exists() for e in rows):dump(OUT/'GPU_DONE.json',dict(scenes=len(rows)));return
  if not made:
   for root,entry in pilots:
    dest=OUT/'pilot'/entry['token']
    if (dest/'DONE.json').exists():continue
    e=dict(entry,split='pilot',dense5=True,full14=True);b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");process(model,e,b,dest);made=True;last_progress=time.time();break
  if not made:
   if time.time()-last_progress>10800:raise TimeoutError('No ready images for3hours; checkpoints preserved')
   time.sleep(10)

if __name__=='__main__':main()
