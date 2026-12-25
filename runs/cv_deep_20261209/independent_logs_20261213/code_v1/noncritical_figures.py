from common import *
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
FOLDER=R/'noncritical_tokens';meta={e['token']:e for e in ROWS};cams=['CAM_F0','CAM_B0','CAM_L0','CAM_R0']
for path in sorted(FOLDER.glob('*.npz'))[:3]:
 z=np.load(path);e=meta[path.stem];columns=[('clean','Original'),('low_ig_25','Remove lowest IG 25%'),('high_ig_25','Remove highest IG 25%'),('geometry_outside_25','Outside corridors + objects 25%'),('random17_25','Random 25%')];columns=[x for x in columns if x[0]=='clean' or 'mask_'+x[0] in z]
 fig,axs=plt.subplots(4,len(columns),figsize=(4*len(columns),9),squeeze=False)
 for c,cam in enumerate(cams):
  rgb=np.asarray(Image.open(P/'data/sensor_blobs'/e['images'][cam]).convert('RGB').resize((1148,672))).copy()
  for j,(key,title) in enumerate(columns):
   edited=rgb.copy()
   if key!='clean':
    mask=np.unpackbits(z['mask_'+key],axis=1)[:,:48*82].reshape(4,48,82)[c];mask=np.asarray(Image.fromarray(mask*255).resize((1148,672),Image.Resampling.NEAREST))>0;edited[mask]=[124,116,104]
   axs[c,j].imshow(edited);axs[c,j].axis('off')
   if c==0:axs[c,j].set_title(title)
   if j==0:axs[c,j].set_ylabel(cam)
 fig.suptitle(path.stem+' | Exact 14x14 input patch masks; these same positions are dropped in token experiment');fig.tight_layout();fig.savefig(R/'figures'/f'noncritical_{path.stem}.png',dpi=115);plt.close(fig)
print('FIGURES_COMPLETE')
