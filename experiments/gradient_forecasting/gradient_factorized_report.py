from common import *
from collections import defaultdict
G=R/'intensity_gradient';groups=defaultdict(list)
for path in (G/'metrics').glob('verified_factored_*.json'):
 z=json.loads(path.read_text());groups[z['name'].rsplit('_s',1)[0]].append(z)
lines=['# Separate temporal magnitude and direction','Magnitude uses nonnegative log-amplitude regression; sign uses active-pixel BCE; activity uses BCE. Avoids mistaking signed-MSE cancellation for absence of magnitude information. All contexts verified current-only.','Mode | seeds | magnitude RMSE | train mean-map magnitude RMSE | magnitude skill % | active sign accuracy % | reconstructed signed RMSE','---|---:|---:|---:|---:|---:|---:'];summary={}
for k,zs in sorted(groups.items()):
 metrics={m:float(np.mean([z['forecast'][m] for z in zs])) for m in ['magnitude_rmse','train_mean_magnitude_rmse','magnitude_skill','active_sign_accuracy','signed_rmse']};metrics['seeds']=len(zs);summary[k]=metrics;lines.append(f"{k} | {len(zs)} | {metrics['magnitude_rmse']:.5f} | {metrics['train_mean_magnitude_rmse']:.5f} | {100*metrics['magnitude_skill']:.2f} | {100*metrics['active_sign_accuracy']:.2f} | {metrics['signed_rmse']:.5f}")
dump(G/'factored_metrics.json',summary);(G/'FACTORED_REPORT.md').write_text('\n'.join(lines)+'\n');print('FACTORED_REPORT_DONE',len(groups),flush=True)
