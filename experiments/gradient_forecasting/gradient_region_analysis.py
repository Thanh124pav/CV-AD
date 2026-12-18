"""Where the actual future pixel-change target places its energy; exploratory old test only."""
from common import *
from scipy.stats import spearmanr
G=R/'intensity_gradient';rows=json.loads((G/'cache_verified.json').read_text())['rows'];records=[]
for w in rows:
 if w['split']!='test':continue
 z=np.load(G/'cache_verified'/f"{w['token']}.npz");cue=np.load(G/'dense'/f"{w['token']}_cues.npz");it=z['target'][:,:,0];mask=z['valid'][:,:,0,None,None];roi=cue['moving_object_roi'];energy=it**2*mask;total=energy.sum();offset=it.mean((-1,-2),keepdims=True);records.append(dict(token=w['token'],anchor=w['anchor'],offset=w['offset'],log=w['log'],It_rms=float(np.sqrt(energy.mean())),moving_roi_area=float(roi.mean()),moving_roi_energy_fraction=float((energy*roi).sum()/max(total,1e-9)),global_camera_offset_energy_fraction=float(np.broadcast_to(offset,it.shape).__pow__(2).sum()/max((it**2).sum(),1e-9)),planned_speed=float(np.linalg.norm(z['trajectory'][0,:2])/z['horizons'][0]),planned_yaw_rate=float(abs(z['trajectory'][-1,2])/z['horizons'][-1])))
means={m:float(np.mean([r[m] for r in records])) for m in ['It_rms','moving_roi_area','moving_roi_energy_fraction','global_camera_offset_energy_fraction']};correlations={}
for x in ['planned_speed','planned_yaw_rate','moving_roi_area']:correlations['It_rms_vs_'+x]=float(spearmanr([r['It_rms'] for r in records],[r[x] for r in records])[0])
original=[]
for r in records:
 if r['offset']!=0:continue
 t=r['token'];b=np.load(OLD/'candidate_bank'/f'{t}.npz');o=np.load(OLD/'metrics'/f'{t}_oracle.npz');keep=np.isfinite(o['oracle']);y=o['oracle'][keep];s=b['baseline'][keep];src=b['sources'][keep];good=(np.prod(o['components'][keep,:4],axis=1)==1)&~np.isin(src,['native','gtrs_native_top64']);quality=pair_accuracy(s[good],y[good]);original.append(dict(**r,original_regret=float(y.max()-y[s.argmax()]),quality_error=1-quality))
for metric in ['original_regret','quality_error']:
 pairs=[r for r in original if np.isfinite(r[metric])];correlations['It_rms_vs_'+metric]=dict(n=len(pairs),spearman=float(spearmanr([r['It_rms'] for r in pairs],[r[metric] for r in pairs])[0]))
result=dict(scope='155 old-test real trajectory windows from3 logs; 39 original ranking anchors. ROI uses future moving GT amodal boxes <30m, speed>.5m/s. Offset energy includes any camera-wide brightness change, not identified exposure causality. All associations exploratory.',mean=means,correlations=correlations,per_window=records);dump(G/'region_analysis.json',result);print(json.dumps({'mean':means,'correlations':correlations},indent=2))
