"""Real logged camera futures; no branch-rendered or counterfactual ground truth."""
from common import *
import pickle
G=R/'intensity_gradient';G.mkdir(exist_ok=True);FD=G/'data';FD.mkdir(exist_ok=True)
for d in ['logs','sensor_blobs']:
 if not (FD/d).exists():(FD/d).symlink_to(P/'data'/d,target_is_directory=True)
rows={};windows=[]
for log in sorted(set(e['log'] for e in ROWS)):
 frames=pickle.load(open(P/'data/logs'/f'{log}.pkl','rb'))
 for e in [e for e in ROWS if e['log']==log]:
  for offset in [-3,-2,-1,0]:
   i=e['index']+offset
   if i<1 or i+8>=len(frames):continue
   windows.append(dict(anchor=e['token'],offset=offset,token=frames[i]['token'],index=i,log=log,split=e['split']))
   for j in range(i-1,i+9):
    f=frames[j];rows[f['token']]=dict(token=f['token'],log=log,index=j,split=e['split'],images={c:f['cams'][c]['data_path'] for c in ['CAM_F0','CAM_B0','CAM_L0','CAM_R0']})
dump(G/'windows.json',windows);dump(FD/'manifest.json',dict(scenes=list(rows.values()),logs={e['log']:e['split'] for e in ROWS},purpose='Actual logged camera frames t-0.5 through t+4.0s, labels only, no future input to current-only models. Overlapping windows stay within original log split.'))
print('GRADIENT_WINDOWS',len(windows),'unique',len({w['token'] for w in windows}),'frames',len(rows),flush=True)
os.environ['CV_FRESH_NAME']='intensity_gradient'
import fresh_fetch
