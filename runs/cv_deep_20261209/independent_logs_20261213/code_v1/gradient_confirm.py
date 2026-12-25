"""Precommitted supplementary confirmation. No sealed numerical labels before13:05.
Only frozen verified-phase current-input families, all three fixed seeds per arm.
"""
from gradient_heads import *
from build_bank import load_model,image_input
@torch.inference_mode()
def run():
 torch.set_num_threads(2);roots=[R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()];folder=G/'confirmation_features';folder.mkdir(exist_ok=True);entries=[(root,e) for root in roots for e in json.loads((root/'data/manifest.json').read_text())['scenes']];encoder=load_model()
 # Feature extraction only; do not open oracle files or compute evaluation here.
 for n,(root,e) in enumerate(entries):
  path=folder/f"{e['token']}.npz"
  if path.exists():continue
  im,_,_=image_input(e);memory=encoder.image_backbone(im,encoder.scene_embeds.repeat(1,1,1,1))[0].half().float().reshape(4,16,256).mean(1);np.savez_compressed(path,current=memory.cpu().numpy())
  if n%20==0:print('GRAD_CONFIRM_FEATURES',n+1,len(entries),flush=True)
 del encoder;torch.cuda.empty_cache();opening=calendar.timegm(time.strptime('2026-12-09 13:05:00','%Y-%m-%d %H:%M:%S'))
 while time.time()<opening:time.sleep(min(20,opening-time.time()))
 models={};arms=['none','temporal','spatial','both','shuffled_temporal']
 for arm in arms:
  paths=[G/'checkpoints'/f'verified_joint_{arm}_s{seed}.pt' for seed in [2,3,5]]
  if not all(p.exists() for p in paths):continue
  for seed,path in zip([2,3,5],paths):
   ckpt=torch.load(path,map_location='cuda',weights_only=False);head=GradientHead().cuda().eval();head.load_state_dict(ckpt['state']);models[f'{arm}_s{seed}']=head
 dump(G/'confirmation_selected.json',dict(arms=arms,seeds=[2,3,5],selected=list(models),rule='Every prespecified verified-phase current-input arm with all3 seeds complete; each model selected by old validation regret only. No fresh selection.',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 records=[]
 for root,e in entries:
  token=e['token'];b=np.load(root/'candidate_bank'/f'{token}.npz');o=np.load(root/'oracle'/f'{token}.npz');keep=o['labelled_indices'];y=o['oracle'];comp=o['components'];src=b['sources'][keep];new=~np.isin(src,['native','gtrs_native_top64']);valid=np.prod(comp[:,:4],axis=1)==1;n=len(keep);cam=torch.from_numpy(np.load(folder/f'{token}.npz')['current']).cuda()[None,None].expand(1,n,4,256);query=torch.from_numpy(np.load(root/'cross_bank'/f'{token}_drivor_depth.npz')['features_4'][keep].astype('float32')).cuda()[None];tr=torch.tensor(b['trajectories'][keep].reshape(1,n,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32);ego=torch.tensor(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None];x=ablate(features(cam,cam,query,tr,ego),'current_summary');scores={'original_drivor':b['baseline'][keep]}
  for name,model in models.items():scores[name]=model.ranking(x)[0,:,-1].cpu().numpy()
  for arm in arms:
   keys=[f'{arm}_s{seed}' for seed in [2,3,5]]
   if all(k in scores for k in keys):scores[arm+'_ensemble3']=np.stack([scores[k] for k in keys]).mean(0)
  for name,s in scores.items():records.append(dict(token=token,log=e['log'],method=name,ooc=pair_accuracy(s[new],y[new]),quality_ooc=pair_accuracy(s[new&valid],y[new&valid]),native_union=pair_accuracy(s[~new],y[~new]),regret=float(y.max()-y[s.argmax()]),zero=float(np.prod(comp[s.argmax(),:4])==0)))
  print('GRAD_CONFIRM',token,flush=True)
 summary={name:{metric:float(np.nanmean([r[metric] for r in records if r['method']==name])) for metric in ['ooc','quality_ooc','native_union','regret','zero']} for name in sorted({r['method'] for r in records})};dump(G/'CONFIRMATION.json',dict(scope='Independent reserved logs, numerical labels opened at13:05 after all fitting cutoff12:55. No fit/tuning follows.',scenes=len(entries),logs=len({e['log'] for _,e in entries}),selected=list(models),summary=summary,per_scene=records,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())));print('GRAD_CONFIRM_DONE',len(entries),flush=True)
if __name__=='__main__':run()
