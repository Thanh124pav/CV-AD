"""Prepare original native/CEM banks as soon as all current-camera images arrive."""
import os
os.environ['CV_FRESH_NAME']='late_confirm_20261211'
from fresh_drivor import *
import fcntl,calendar

def run():
 while not (FD/'manifest.json').exists():time.sleep(3)
 lock=open(FRESH/'native_generation.lock','w');fcntl.flock(lock,fcntl.LOCK_EX);torch.set_num_threads(4);model=load_model().eval();rows=json.loads((FD/'manifest.json').read_text())['scenes'];folder=FRESH/'native_bank';folder.mkdir(exist_ok=True);(FRESH/'cross_bank').mkdir(exist_ok=True);link=FRESH/'candidate_bank'
 if not link.exists():link.symlink_to(folder,target_is_directory=True)
 deadline=calendar.timegm(time.strptime('2026-12-11 11:30:00','%Y-%m-%d %H:%M:%S'))
 while time.time()<deadline:
  made=False
  for e in rows:
   target=folder/f"{e['token']}.npz"
   if target.exists() or not all((P/'data/sensor_blobs'/path).is_file() for path in e['images'].values()):continue
   with torch.inference_mode():
    frames=pickle.load(open(FD/'logs'/f"{e['log']}.pkl",'rb'));i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],FD/'sensor_blobs',4,10,SensorConfig.build_no_sensors());inp=scene.get_agent_input();ego=np.stack([np.r_[s.ego_pose,s.ego_velocity,s.ego_acceleration,s.driving_command] for s in inp.ego_statuses]).astype('float32');image,ks,rts=image_input(e);tr,src,gens,dist,taps,score,extra=generate(model,image,torch.tensor(ego,device='cuda')[None]);w=corridor_weights(tr,ks,rts);out=dict(trajectories=tr.cpu().numpy(),sources=src,generation=gens,native_distance=dist.cpu().numpy(),baseline=score(tr[None])[0].cpu().numpy(),ego=ego,ks=ks,rts=rts,visible_cells=w.sum((1,2,3)).cpu().numpy())
    for depth,patch in taps.items():
     g,l,rand=pooled_features(patch,w);out.update({f'patches_{depth}':patch.cpu().half().numpy(),f'global_{depth}':g.cpu().half().numpy(),f'local_{depth}':l.cpu().half().numpy(),f'random_{depth}':rand.cpu().half().numpy()})
    for key,value in extra.items():out[key]=value.cpu().numpy()
   tmp=target.with_suffix('.partial')
   with tmp.open('wb') as f:np.savez_compressed(f,**out)
   tmp.replace(target);made=True;n=len(list(folder.glob('*.npz')));dump(FRESH/'native_progress.json',dict(scenes=n,total=len(rows),token=e['token']));print('INCREMENTAL_NATIVE',n,len(rows),e['token'],flush=True)
  if all((folder/f"{e['token']}.npz").exists() for e in rows):dump(FRESH/'NATIVE_DONE.json',dict(scenes=len(rows)));return
  if not made:time.sleep(5)
 raise RuntimeError('Incremental generation deadline; completed scene caches retained')
if __name__=='__main__':run()
