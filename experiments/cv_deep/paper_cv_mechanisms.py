"""Outcome-blind visual mechanisms; run after frozen primary prediction/outcome gate."""
from paper_cv_features import *
from paper_cv_analysis import paired
import itertools,csv

def analyze(manifest):
 spatial=[];interactions=[];controls=[];feature_pairs=[];dimensions=[];dose=[]
 for e in manifest['scenes']:
  folder=OUT/'scenes'/e['token'];p=np.load(folder/'profiles.npz');sp=np.load(folder/'spatial56.npz');regions=json.loads(str(sp['regions']));top=json.loads(str(p['top_regions']));v=sp['potential'];mass=np.sort(v*v)[::-1];fraction=float((np.searchsorted(np.cumsum(mass),.8*mass.sum())+1)/len(mass)) if mass.sum()>0 else 1.;ids=p['diverse_ids'];baseline=p['scores'][0];scale=max(float(baseline[ids].std()),1e-3)
  for fi,r in enumerate(top):spatial.append(dict(token=e['token'],log=e['log'],split=e['split'],location=e['map_location'],feature=fi,camera=r['camera'],x=r['x'],y=r['y'],side=r['side'],energy80_window_fraction=fraction))
  # Compare isolated full-strength suppression vectors across fixed diverse candidates.
  isolated=[]
  for fi in range(5):
   vis=np.zeros(5);vis[fi]=-1;idx=np.flatnonzero(np.all(np.isclose(p['profiles'],vis),axis=1));assert len(idx)==1;d=(p['scores'][idx[0],ids]-baseline[ids])/scale;isolated.append(d-d.mean())
  eigen=np.linalg.eigvalsh(np.array(isolated)@np.array(isolated).T).clip(0);dimensions.append(dict(token=e['token'],log=e['log'],split=e['split'],effective_dimension=float(eigen.sum()**2/(eigen@eigen)) if eigen@eigen>1e-20 else 0.,first_component_fraction=float(eigen[-1]/eigen.sum()) if eigen.sum()>1e-20 else 0.))
  sc=np.load(folder/'scale_controls.npz')
  for score,meta in zip(sc['scores'],json.loads(str(sc['metadata']))):
   delta=score[ids]-baseline[ids];dose.append(dict(token=e['token'],log=e['log'],split=e['split'],**meta,response=float(np.sqrt(np.mean((delta-delta.mean())**2))/scale)))
  for a,b in itertools.combinations(range(5),2):
   da,db=isolated[a],isolated[b];den=np.linalg.norm(da)*np.linalg.norm(db);feature_pairs.append(dict(token=e['token'],log=e['log'],split=e['split'],feature_a=a,feature_b=b,cosine=float(da@db/den) if den>1e-12 else None))
  if e['dense5']:
   winner=int(baseline.argmax());runner=int(p['diverse_ids'][1]);values=np.c_[p['scores'][:,winner]-p['scores'][:,runner],p['logits'][:,winner,:3]];names=['score_margin','NOC_logit','DAC_logit','DDC_logit'];ix=np.ravel_multi_index(np.rint((p['profiles']+1)*2).astype(int).T,(5,)*5);grid=np.empty_like(values);grid[ix]=values;grid=grid.reshape((5,)*5+(4,))
   for fi in range(5):
    change=np.take(grid,4,axis=fi)-np.take(grid,0,axis=fi);reference=change[(2,)*4];flat=change.reshape(-1,4)
    for j,name in enumerate(names):
     nonzero=np.abs(flat[:,j])>1e-6;ref=reference[j];flip=float(np.mean(flat[nonzero,j]*ref<0)) if np.any(nonzero) and abs(ref)>1e-6 else None;interactions.append(dict(token=e['token'],log=e['log'],split=e['split'],feature=fi,variable=name,reference_sharp_minus_blur=float(ref),conditional_min=float(flat[:,j].min()),conditional_max=float(flat[:,j].max()),opposite_sign_fraction=flip,nonzero_contexts=int(nonzero.sum()),contexts=len(flat)))
  path=OUT/'cv_controls'/f"{e['token']}.npz"
  if path.exists():
   c=np.load(path);metadata=json.loads(str(c['metadata']))
   for score,meta in zip(c['scores'],metadata):
    delta=score[ids]-baseline[ids];effect=float(np.sqrt(np.mean((delta-delta.mean())**2))/scale);controls.append(dict(token=e['token'],log=e['log'],split=e['split'],feature=meta['feature'],kind=meta['kind'],response=effect,pixel_rms=meta['pixel_rms'],roi_mean_shift_l2=float(np.linalg.norm(meta['roi_mean_shift']))))
 contrasts=[]
 for kind in ['edge_high','edge_low']:
  pairedrows=[dict(r,method=r['kind'],effect=r['response']) for r in controls if r['kind'] in [kind,'random_pixels']]
  # Average five within-scene features before log-cluster bootstrap.
  scene=[]
  for token in sorted({r['token'] for r in pairedrows}):
   for method in [kind,'random_pixels']:
    rs=[r for r in pairedrows if r['token']==token and r['method']==method];scene.append(dict(token=token,log=rs[0]['log'],method=method,effect=float(np.mean([r['effect'] for r in rs]))))
  contrasts.append(dict(kind=kind,versus='random_pixels',contrast=paired(scene,kind,'random_pixels',['effect'])))
 result=dict(spatial=spatial,effective_dimensions=dimensions,multiscale_dose=dose,isolated_feature_correlations=feature_pairs,conditional_sign_changes=interactions,cv_controls=controls,matched_structure_contrasts=contrasts,interpretation='Response is centered ranking-score change across the same diverse candidates, not accuracy. Conditional sign reversal means the same blur-to-sharp contrast changes direction with other features; not proof of semantic causal understanding. Sobel contrasts match pixel count and perturbation RMS. Context correlations/ANOVA are within an artificial intervention grid. All mechanism analyses are exploratory, separate from the locked gain test.')
 dump(OUT/'VISUAL_MECHANISMS.json',result)
 for name,rows in [('spatial_top5',spatial),('effect_dimensions',dimensions),('multiscale_dose',dose),('feature_correlations',feature_pairs),('conditional_sign_changes',interactions),('cv_structure_controls',controls)]:
  if rows:
   with (OUT/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 make_visuals(manifest)
 return result


def make_visuals(manifest):
 from PIL import Image
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
 for split in ['train','val','test']:
  eligible=[e for e in manifest['scenes'] if e['split']==split and e.get('dense5',False)]
  if not eligible:continue
  e=eligible[0];folder=OUT/'scenes'/e['token'];p=np.load(folder/'profiles.npz');sp=np.load(folder/'spatial56.npz');regions=json.loads(str(sp['regions']));top=json.loads(str(p['top_regions']));fig,axes=plt.subplots(2,4,figsize=(18,6));vmax=max(float(sp['potential'].max()),1e-6)
  for cam,name in enumerate(['CAM_F0','CAM_B0','CAM_L0','CAM_R0']):
   rgb=np.array(Image.open(P/'data/sensor_blobs'/e['images'][name]).convert('RGB').resize((1148,672)));heat=np.zeros((672,1148));count=np.zeros_like(heat)
   for r,v in zip(regions,sp['potential']):
    if r['camera']==cam:
     x,y=r['x'],r['y'];heat[y:y+56,x:x+56]+=v;count[y:y+56,x:x+56]+=1
   axes[0,cam].imshow(rgb);axes[1,cam].imshow(rgb);axes[1,cam].imshow(heat/np.maximum(count,1),alpha=.65,cmap='magma',vmin=0,vmax=vmax)
   for fi,r in enumerate(top):
    if r['camera']==cam:
     axes[0,cam].add_patch(Rectangle((r['x'],r['y']),56,56,fill=False,color=plt.cm.tab10(fi),lw=2));axes[0,cam].text(r['x'],r['y']-3,f'F{fi+1}',color=plt.cm.tab10(fi),fontsize=9,weight='bold')
   axes[0,cam].set_title(name)
   for row in range(2):axes[row,cam].axis('off')
  fig.suptitle(f'{split}: {e["token"]}; top5 and exhaustive56px response (same scale across cameras)');fig.tight_layout();fig.savefig(figdir/f'localization_{split}.png',dpi=150);plt.close(fig)
