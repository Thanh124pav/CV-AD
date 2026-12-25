from common import *
from collections import defaultdict
from scipy.stats import spearmanr
G=R/'intensity_gradient';groups=defaultdict(list)
for path in (G/'metrics').glob('*_dense_*.json'):
 z=json.loads(path.read_text());groups[(z['phase'],z['depth'],z['mode'])].append(z)
lines=['# Spatially preserved gradient controls','All modes use identical real-trajectory windows with past and current patch features available. Future pixels remain targets only. Same head capacity across modes; zero mode sees camera/position/plan/time only. Depth3 vs12 tests recoverability without global pooling.','Phase/depth/mode | seeds | current spatial MAE | zero baseline MAE | future It RMSE | zero-change RMSE | active temporal sign accuracy | moving-ROI It RMSE','---|---:|---:|---:|---:|---:|---:|---:'];summary={}
for key,zs in sorted(groups.items()):
 vals=dict(seeds=len(zs),current_spatial_mae=float(np.mean([z['current_spatial_mae'] for z in zs])),current_spatial_zero_mae=float(np.mean([z['current_spatial_zero_mae'] for z in zs])),future_It_rmse=float(np.mean([z['forecast_test']['It']['rmse'] for z in zs])),zero_change_It_rmse=float(np.mean([z['forecast_test']['It']['persistence_rmse'] for z in zs])),future_It_sign=float(np.mean([z['forecast_test']['It']['active_sign_accuracy'] for z in zs])),moving_ROI_It_rmse=float(np.mean([z['moving_gt_roi']['It_rmse'] for z in zs])),split_windows=zs[0]['split_windows']);summary['_'.join(map(str,key))]=vals;lines.append(f"{'/'.join(map(str,key))} | {len(zs)} | {vals['current_spatial_mae']:.5f} | {vals['current_spatial_zero_mae']:.5f} | {vals['future_It_rmse']:.5f} | {vals['zero_change_It_rmse']:.5f} | {vals['future_It_sign']:.3f} | {vals['moving_ROI_It_rmse']:.5f}")
correlations={};lookup={e['token']:e for e in ROWS}
for phase in ['full']:
 for depth in [3,12]:
  for mode in ['current','history','cv_history']:
   errors={};rankregrets={}
   for seed in [2,3,5]:
    name=f'{phase}_dense_d{depth}_{mode}_s{seed}';path=G/'predictions'/f'{name}.npz';rank=G/'metrics'/f'verified_joint_none_s{seed}.json'
    if not(path.exists() and rank.exists()):continue
    z=np.load(path);scale=torch.load(G/'checkpoints'/f'{name}.pt',map_location='cpu',weights_only=False)['scale'].numpy()[0];regrets={r['token']:r['regret'] for r in json.loads(rank.read_text())['per_scene'] if r['split']=='test'}
    for i,t in enumerate(z['tokens']):
     t=str(t)
     if t not in regrets:continue
     truth=np.load(G/f'cache_{phase}'/f'{t}.npz');m=truth['valid'][:,:,0,None,None];err=(z['prediction'][i,1:,:,0].astype('float32')*scale[:,:,0]-truth['target'][:,:,0]);rmse=float(np.sqrt((err**2*m).sum()/max(1,np.broadcast_to(m,err.shape).sum())));errors.setdefault(t,[]).append(rmse);rankregrets.setdefault(t,[]).append(regrets[t])
   if len(errors)>3:
    xs=np.array([np.mean(v) for v in errors.values()]);ys=np.array([np.mean(rankregrets[t]) for t in errors]);correlations[f'{phase}_d{depth}_{mode}']=dict(scenes=len(errors),spearman=float(spearmanr(xs,ys)[0]),note='Exploratory association: logged-plan gradient error versus no-aux ranking regret across candidate sets. No causal interpretation.')
lines+=['','Exploratory forecast-error vs ranking-regret correlations:',json.dumps(correlations,indent=2),'','A failure of global pooling is not evidence that dense backbone features lack image gradients. Current-image reconstruction is a positive control, not future forecasting. Raw image derivatives contain ego motion, moving objects and illumination. Motion cues and moving-object ROI diagnostics are explicit.']
dump(G/'dense_metrics.json',dict(summary=summary,correlations=correlations));(G/'DENSE_REPORT.md').write_text('\n'.join(lines)+'\n');print('DENSE_REPORT_DONE',len(groups),flush=True)
