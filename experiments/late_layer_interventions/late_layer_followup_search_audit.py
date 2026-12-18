"""Retrospective audit of the three catastrophic CEM tails; no fit or selection.
Labels ALL5x64 samples and means for original/value/random in the same scenes.
"""
from common import *
from oracle_navsim_official_raw_pdms import evaluate
import lzma,pickle,concurrent.futures
from scipy.stats import spearmanr
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=R/'late_layer_followup_20261211';CEM=OUT/'cem';A=CEM/'search_audit';A.mkdir(exist_ok=True)
METHODS=['original_toad','value_native_calibrated','random_native_calibrated'];TOKENS=['440aa8c70162595c','8545c805f054510b','388cb61fa0d35738']

def entries():
 result={}
 for root in [R/'fresh',R/'fresh_expanded']:
  for e in json.loads((root/'data/manifest.json').read_text())['scenes']:result[e['token']]=(root,e)
 return result

def process(token):
 root,e=entries()[token];target=A/f'{token}_oracle.npz'
 if target.exists():return token
 z=np.load(CEM/'replication'/f'{token}.npz');tr=[];meta=[]
 for method in METHODS:
  for generation in range(1,6):
   sampled=z[f'{method}_gen{generation}_samples_traj'][0]
   for ci,t in enumerate(sampled):tr.append(t);meta.append((method,generation,'sample',ci))
  for generation in range(6):tr.append(z[f'{method}_gen{generation}_mean_traj'][0,0]);meta.append((method,generation,'mean',0))
 cache=pickle.load(lzma.open(root/'metric_cache'/e['log']/'unknown'/token/'metric_cache.pkl','rb'));result=evaluate(cache,np.stack(tr),check=True);np.savez_compressed(target,**result,method=np.array([m[0] for m in meta]),generation=np.array([m[1] for m in meta]),kind=np.array([m[2] for m in meta]),sample_id=np.array([m[3] for m in meta]));print('SEARCH_AUDIT_ORACLE_DONE',token,len(meta),flush=True);return token

def run():
 dump(A/'protocol.json',dict(tokens=TOKENS,selection='Post-hoc three catastrophic new-zero-multiplier scenes from value-native-calibrated CEM; diagnostic selection, not new method validation.',methods=METHODS,targets='All5x64 sampled trajectories and6means per method (978trajectories/scene), canonical oracle equivalence checks enabled.',scope='Does search lack feasible candidates or incorrectly prefer infeasible ones? No outcome-driven fitting or candidate filtering.'))
 with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(process,TOKENS))
 records=[];fig,axs=plt.subplots(3,2,figsize=(12,11));lookup=entries()
 for ri,token in enumerate(TOKENS):
  root,e=lookup[token];z=np.load(CEM/'replication'/f'{token}.npz');o=np.load(A/f'{token}_oracle.npz');final=np.load(CEM/'replication'/f'{token}_oracle.npz');by={str(m):i for i,m in enumerate(final['methods'])};native=np.load(root/'candidate_bank'/f'{token}.npz')['native']
  for method in METHODS:
   means=[];valid_elite=[]
   for generation in range(1,6):
    take=(o['method']==method)&(o['generation']==generation)&(o['kind']=='sample');y=o['oracle'][take];c=o['components'][take];scores=z[f'{method}_gen{generation}_scores'][0];elite=z[f'{method}_gen{generation}_elite_idx'][0];valid=np.prod(c[:,:4],axis=1)==1;meanidx=np.flatnonzero((o['method']==method)&(o['generation']==generation)&(o['kind']=='mean'))[0];traj=z[f'{method}_gen{generation}_samples_traj'][0];dist=np.linalg.norm(traj[:,None,:,:2]-native[None,:,:,:2],axis=-1).mean(-1).min(-1);means.append(float(o['oracle'][meanidx]));valid_elite.append(float(valid[elite].mean()));records.append(dict(token=token,log=e['log'],method=method,generation=generation,sample_valid=float(valid.mean()),elite_valid=float(valid[elite].mean()),sample_mean_pdms=float(y.mean()),elite_mean_pdms=float(y[elite].mean()),best_available_pdms=float(y.max()),score_top1_pdms=float(y[scores.argmax()]),mean_pdms=float(o['oracle'][meanidx]),mean_DAC=float(o['components'][meanidx,1]),sample_DAC=float(c[:,1].mean()),elite_DAC=float(c[elite,1].mean()),score_oracle_spearman=float(spearmanr(scores,y).statistic) if np.std(y)>1e-12 else None,sample_native_distance=float(dist.mean()),elite_native_distance=float(dist[elite].mean())))
   axs[ri,0].plot(range(1,6),means,marker='o',label=method);axs[ri,1].plot(range(1,6),valid_elite,marker='o',label=method)
  for col,title in [(0,'PDMS of Gaussian mean'),(1,'Fully-valid fraction in elite8')]:axs[ri,col].set(title=token+' | '+title,xlabel='CEM generation',ylim=(-.05,1.05));axs[ri,col].grid(alpha=.2);axs[ri,col].legend(fontsize=7)
  # Current camera + exact patch mask and a BEV map/trajectory overlay.
  cache=pickle.load(lzma.open(root/'metric_cache'/e['log']/'unknown'/token/'metric_cache.pkl','rb'));image=np.asarray(Image.open(P/'data/sensor_blobs'/e['images']['CAM_F0']).convert('RGB').resize((1148,672)));mask=np.unpackbits(z['native_mask'],axis=1)[:,:48*82].reshape(4,48,82)[0];mask=np.asarray(Image.fromarray(mask.astype('uint8')*255).resize((1148,672),Image.Resampling.NEAREST))>0;overlay=image.copy();overlay[mask]=(overlay[mask]*.65+np.array([255,40,40])*.35).astype('uint8');cf,ca=plt.subplots(1,2,figsize=(13,5));ca[0].imshow(overlay);ca[0].axis('off');ca[0].set_title('Current front image; amplified patch positions')
  ego=cache.ego_state.rear_axle;cs,sn=np.cos(ego.heading),np.sin(ego.heading)
  for geom in cache.drivable_area_map._geometries:
   parts=list(geom.geoms) if hasattr(geom,'geoms') else [geom]
   for poly in parts:
    if not hasattr(poly,'exterior'):continue
    xy=np.asarray(poly.exterior.coords);dx=xy[:,0]-ego.x;dy=xy[:,1]-ego.y;x=cs*dx+sn*dy;y=-sn*dx+cs*dy
    if ((abs(y)<30)&(x>-20)&(x<80)).any():ca[1].fill(y,x,color='#eeeeee',edgecolor='#cccccc',lw=.3)
  for method,color in [('anchor','black'),('original_toad','green'),('value_native_calibrated','red'),('random_native_calibrated','blue')]:
   tr=z[method];idx=by[method];ca[1].plot(tr[:,1],tr[:,0],marker='.',color=color,label=f'{method}: PDMS{100*final["oracle"][idx]:.1f}, DAC{final["components"][idx,1]:.1f}')
  ca[1].set(xlabel='ego lateral y (m)',ylabel='ego forward x (m)',xlim=(-15,15),ylim=(-5,65),title='Map polygons and selected trajectories');ca[1].set_aspect('equal');ca[1].legend(fontsize=7);cf.suptitle(token+' | retrospective CEM failure diagnostic');cf.tight_layout();cf.savefig(A/f'{token}_case.png',dpi=150);plt.close(cf)
 fig.tight_layout();fig.savefig(A/'generation_curves.png',dpi=160);plt.close(fig);dump(A/'RESULTS.json',dict(per_generation=records,scope='Post-hoc tail-selected diagnostics; values descriptive of these3cases. Actual scored sample contexts64 preserved; oracle labels independently evaluated.'))
 lines=['# CEM tail diagnosis: what failed and when?','Three catastrophic scenes chosen retrospectively from CEM failures; no fitting. For each scene, oracle labels cover5x64samples+6means for original/value/random. These are diagnostics, not a new held-out benchmark.','token | method | gen | sample valid % | elite valid % | mean PDMS | elite DAC % | best available PDMS','---|---|---:|---:|---:|---:|---:|---:']
 for r in records:lines.append(f'{r["token"]} | {r["method"]} | {r["generation"]} | {100*r["sample_valid"]:.1f} | {100*r["elite_valid"]:.1f} | {100*r["mean_pdms"]:.1f} | {100*r["elite_DAC"]:.1f} | {100*r["best_available_pdms"]:.1f}')
 lines+=['','![Generation curves](generation_curves.png)']
 for token in TOKENS:lines+=['',f'![{token}]({token}_case.png)']
 (A/'REPORT.md').write_text('\n'.join(lines)+'\n');dump(A/'DONE.json',dict(scenes=len(TOKENS),labelled_trajectories=len(TOKENS)*978));print('SEARCH_AUDIT_REPORT_DONE',flush=True)
if __name__=='__main__':run()
