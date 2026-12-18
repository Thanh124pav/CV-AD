from common import *
from PIL import Image
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
G=R/'intensity_gradient';folder=G/'figures';folder.mkdir(exist_ok=True);models=['verified_probe_scorer_query_s2','full_dense_d12_current_s2','full_dense_d12_cv_history_s2'];loaded={}
for name in models:
 path=G/'predictions'/f'{name}.npz'
 if not path.exists():continue
 z=np.load(path);scale=torch.load(G/'checkpoints'/f'{name}.pt',map_location='cpu',weights_only=False)['scale'].numpy()[0];loaded[name]=(z,{str(t):i for i,t in enumerate(z['tokens'])},scale)
selected=[next(e for e in ROWS if e['log']==log) for log in sorted({e['log'] for e in ROWS if e['split']=='test'})]
for e in selected:
 t=e['token'];truth=np.load(G/'cache_full'/f'{t}.npz');frames=pickle.load(open(P/'data/logs'/f"{e['log']}.pkl",'rb'));names=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];available=[name for name,(z,idx,scale) in loaded.items() if t in idx];fig,axs=plt.subplots(4,3+len(available),figsize=(4*(3+len(available)),10),squeeze=False)
 for c,cam in enumerate(names):
  for j,index in enumerate([e['index'],e['index']+1]):axs[c,j].imshow(Image.open(P/'data/sensor_blobs'/frames[index]['cams'][cam]['data_path']));axs[c,j].axis('off');axs[c,j].set_title(cam+(' current' if j==0 else ' future +0.5s'))
  gt=truth['target'][0,c,0];vmax=max(.02,float(np.percentile(abs(gt),99)));axs[c,2].imshow(gt,cmap='RdBu_r',vmin=-vmax,vmax=vmax);axs[c,2].set_title('Real signed It');axs[c,2].axis('off')
  for j,name in enumerate(available):
   z,idx,scale=loaded[name];h=0 if '_probe_' in name else 1;pred=z['prediction'][idx[t],h,c,0].astype('float32')*float(scale[0,0,0,0,0]);axs[c,j+3].imshow(pred,cmap='RdBu_r',vmin=-vmax,vmax=vmax);axs[c,j+3].set_title(name.replace('full_','').replace('_s2',''));axs[c,j+3].axis('off')
 fig.suptitle(t+' | Same camera pixel locations: red brightening, blue darkening; same scale per camera');fig.tight_layout();fig.savefig(folder/f'{t}_It_forecast.png',dpi=110);plt.close(fig)
print('GRADIENT_FIGURES_DONE',flush=True)
