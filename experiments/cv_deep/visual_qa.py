from common import *
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
rows=[]
for e in ROWS:
 p=R/'objects'/f"{e['token']}.npz"
 if e['split']=='test' and p.exists():
  z=np.load(p);ids=z['labelled_ids'];y=z['oracle'];s=z['clean'][ids];rows.append((float(y.max()-y[s.argmax()]),e))
for n,(regret,e) in enumerate(sorted(rows,key=lambda x:-x[0])[:3]):
 z=np.load(R/'objects'/f"{e['token']}.npz");dp=R/'detections'/f"{e['token']}.npz";det=np.load(dp)['detections'] if dp.exists() else np.zeros((0,7));fig,axs=plt.subplots(2,4,figsize=(20,6))
 for cam,name in enumerate(['CAM_F0','CAM_B0','CAM_L0','CAM_R0']):
  im=np.array(Image.open(P/'data/sensor_blobs'/e['images'][name]).convert('RGB').resize((1148,672)))
  for ax in axs[:,cam]:ax.imshow(im);ax.set_xlim(0,1148);ax.set_ylim(672,0);ax.axis('off')
  gt=z['objects'];idx=np.where(gt[:,1]==cam)[0];idx=sorted(idx,key=lambda j:gt[j,6])[:20]
  for j in idx:
   row=gt[j];lo=row[2:4];hi=row[4:6];axs[0,cam].add_patch(Rectangle(lo,*(hi-lo),fill=False,color='lime',linewidth=.8));axs[0,cam].text(*lo,f'{row[6]:.0f}m',color='yellow',fontsize=5)
  for d in det[det[:,0]==cam]:axs[1,cam].add_patch(Rectangle(d[1:3],*(d[3:5]-d[1:3]),fill=False,color='red',linewidth=.8))
  axs[0,cam].set_title(name+' amodal projected GT');axs[1,cam].set_title('COCO detector')
 fig.suptitle(f"{e['token']} | original top1 regret={regret*100:.1f} PDMS points | diagnostic projection, NOT visible-GT evaluation");fig.tight_layout();fig.savefig(R/'figures'/f'projection_detection_qa_{n}.png',dpi=120);plt.close(fig)
 print('QA_FIGURE',n,e['token'],flush=True)
