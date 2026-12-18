"""Batch 201 hypothetical plans per scene; only real logged plan has camera GT."""
from gradient_heads import *
@torch.inference_mode()
def run():
 torch.set_num_threads(2);phase='verified';name='verified_joint_both_s2';checkpoint=G/'checkpoints'/f'{name}.pt'
 if not checkpoint.exists():return
 saved=torch.load(checkpoint,map_location='cuda',weights_only=False);model=GradientHead().cuda().eval();model.load_state_dict(saved['state']);data=get_data(phase);folder=G/'candidate_forecasts';folder.mkdir(exist_ok=True);selected=[]
 for log in sorted({e['log'] for e in ROWS if e['split']=='test'}):selected.append(next(e for e in ROWS if e['log']==log))
 rows=[]
 for e in selected:
  token=e['token'];b=np.load(OLD/'candidate_bank'/f'{token}.npz');o=np.load(OLD/'metrics'/f'{token}_oracle.npz');keep=np.isfinite(o['oracle']);feat=np.load(OLD/'cross_bank'/f'{token}_drivor_depth.npz')['features_4'][keep].astype('float32');n=int(keep.sum());memory=np.load(R/'temporal/cache'/f'{token}.npz')['memory'].astype('float32');cur=torch.tensor(memory[-1].reshape(4,16,256).mean(1),device='cuda')[None].expand(n,4,256);prev=torch.tensor(memory[-2].reshape(4,16,256).mean(1),device='cuda')[None].expand(n,4,256);tr=torch.tensor(b['trajectories'][keep].reshape(n,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32);ego=torch.tensor(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None].expand(n,11);x=ablate(features(cur,prev,torch.from_numpy(feat).cuda(),tr,ego),'current_summary');h=torch.arange(1,9,device='cuda')[None].expand(n,8)*.5;pred=torch.cat([model.gradient(x[z],tr[z],h[z]) for z in torch.arange(n,device='cuda').split(24)])*data['scale'];gi=next(i for i,w in enumerate(data['rows']) if w['token']==token and w['offset']==0);gpred=model.gradient(ablate(data['x'][gi:gi+1],'current_summary'),data['tr'][gi:gi+1],data['h'][gi:gi+1])*data['scale'];gt=data['y'][gi:gi+1]*data['scale'];mask=data['mask'][gi:gi+1];rmse=float((((gpred-gt).square()*mask).sum()/mask.sum()).sqrt());diversity=float(pred.std(0).mean());np.savez_compressed(folder/f'{token}.npz',candidate_prediction=pred.cpu().half().numpy(),candidate_trajectory=b['trajectories'][keep],sources=b['sources'][keep],logged_prediction=gpred[0].cpu().half().numpy(),logged_gt=gt[0].cpu().numpy(),logged_gt_valid=mask[0].cpu().numpy(),logged_trajectory=data['tr'][gi].cpu().numpy().reshape(8,3)*[30,10,np.pi],candidate_has_branch_gt=np.zeros(n,bool));rows.append(dict(token=token,log=e['log'],candidates=n,forecast_mean_std=diversity,logged_plan_rmse=rmse,candidate_GT_available=0));print('MULTITRAJECTORY_FORECAST',rows[-1],flush=True)
 dump(G/'candidate_forecasts.json',dict(model=name,scope='201 planned trajectories predicted in batches per same start; candidate branch futures unavailable, so no candidate accuracy is reported. Only actual logged-plan forecast is compared with real future camera GT.',scenes=rows))
if __name__=='__main__':
 run()
 import subprocess
 for script in ['gradient_dense_report.py','gradient_figures.py','gradient_report.py']:subprocess.run([sys.executable,'experiments/gradient_forecasting/'+script],cwd=P,check=True)
