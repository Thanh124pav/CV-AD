"""New-log candidate generation, with original frozen generator/CEM, no fitting."""
from common import *
import pickle,argparse
from build_bank import load_model,image_input,generate,corridor_weights,pooled_features
import navsim
navsim.__path__.append(str(P/'NAVSIM-official/navsim'))
from navsim.common.dataclasses import Scene,SensorConfig
FRESH=R/os.environ.get('CV_FRESH_NAME','fresh');FD=FRESH/'data'
@torch.inference_mode()
def native(limit):
 model=load_model();rows=json.loads((FD/'manifest.json').read_text())['scenes'];folder=FRESH/'native_bank';folder.mkdir(exist_ok=True);(FRESH/'cross_bank').mkdir(exist_ok=True);link=FRESH/'candidate_bank'
 if not link.exists():link.symlink_to(folder,target_is_directory=True)
 for n,e in enumerate(rows[:limit]):
  target=folder/f"{e['token']}.npz"
  if target.exists():continue
  frames=pickle.load(open(FD/'logs'/f"{e['log']}.pkl",'rb'));i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],FD/'sensor_blobs',4,10,SensorConfig.build_no_sensors());inp=scene.get_agent_input();ego=np.stack([np.r_[s.ego_pose,s.ego_velocity,s.ego_acceleration,s.driving_command] for s in inp.ego_statuses]).astype('float32');image,ks,rts=image_input(e)
  tr,src,gens,dist,taps,score,extra=generate(model,image,torch.tensor(ego,device='cuda')[None]);w=corridor_weights(tr,ks,rts);out=dict(trajectories=tr.cpu().numpy(),sources=src,generation=gens,native_distance=dist.cpu().numpy(),baseline=score(tr[None])[0].cpu().numpy(),ego=ego,ks=ks,rts=rts,visible_cells=w.sum((1,2,3)).cpu().numpy())
  for depth,patch in taps.items():
   g,l,rand=pooled_features(patch,w);out.update({f'patches_{depth}':patch.cpu().half().numpy(),f'global_{depth}':g.cpu().half().numpy(),f'local_{depth}':l.cpu().half().numpy(),f'random_{depth}':rand.cpu().half().numpy()})
  for k,v in extra.items():out[k]=v.cpu().numpy()
  np.savez_compressed(target,**out);print('FRESH_NATIVE',n+1,e['token'],len(tr),flush=True)
@torch.inference_mode()
def common():
 model=load_model();rows=json.loads((FD/'manifest.json').read_text())['scenes'];folder=FRESH/'common_bank';folder.mkdir(exist_ok=True);selection={}
 for n,e in enumerate(rows):
  token=e['token'];target=folder/f'{token}.npz';b=np.load(FRESH/'native_bank'/f'{token}.npz');c=np.load(FRESH/'cross_bank'/f'{token}_gtrs.npz');source=c['sources'];take=np.sort(np.r_[np.where(source=='native')[0],np.where(source=='independent')[0][::4],np.where(source=='cem')[0][::8],np.where(source=='cem_mean')[0],np.where(source=='gtrs_native_top64')[0]]);selection[token]=take.tolist()
  if target.exists():continue
  image,ks,rts=image_input(e);tr=c['trajectories40'][:,4::5];trt=torch.tensor(tr,device='cuda');ego=torch.tensor(b['ego'][-1],device='cuda')[None];et=model.hist_encoding(ego)[:,None];scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));out={k:b[k] for k in b.files};out.update(trajectories=tr,trajectories40=c['trajectories40'],sources=source,baseline=model._score_trajectories(trt[None],scene,et)[0].cpu().numpy(),native_distance=(trt[:,None,:,:2]-torch.tensor(b['native'],device='cuda')[None,:,:,:2]).norm(dim=-1).mean(-1).min(-1).values.cpu().numpy(),generation=np.r_[b['generation'],np.full(64,-1)])
  weights=corridor_weights(trt,ks,rts);out['visible_cells']=weights.sum((1,2,3)).cpu().numpy()
  for d in [3,6,9,12]:
   g,l,rand=pooled_features(torch.tensor(b[f'patches_{d}'],device='cuda'),weights);out[f'global_{d}']=g.cpu().numpy();out[f'local_{d}']=l.cpu().numpy();out[f'random_{d}']=rand.cpu().numpy()
  x=model.pos_embed(trt[None].flatten(-2));features={}
  for d,layer in enumerate(model.scorer_attention.layers,1):x=layer(x,scene);features[f'features_{d}']=(x+et)[0].cpu().half().numpy()
  np.savez_compressed(FRESH/'cross_bank'/f'{token}_drivor_depth.npz',**features);np.savez_compressed(target,**out);print('FRESH_COMMON',n+1,token,len(tr),'labels',len(take),flush=True)
 dump(FRESH/'labelled_indices.json',selection);link=FRESH/'candidate_bank'
 if link.is_symlink():link.unlink()
 link.symlink_to(folder,target_is_directory=True);dump(FRESH/'banks_complete.json',dict(scenes=len(rows)))
if __name__=='__main__':
 # Share new-cohort native cache with the incremental image-fetch worker.
 if os.environ.get('CV_FRESH_NAME')=='late_confirm_20261211':
  import fcntl
  _native_lock=open(FRESH/'native_generation.lock','w');fcntl.flock(_native_lock,fcntl.LOCK_EX)
 torch.set_num_threads(4);p=argparse.ArgumentParser();p.add_argument('--common',action='store_true');p.add_argument('--limit',type=int,default=100000);a=p.parse_args();common() if a.common else native(a.limit)
