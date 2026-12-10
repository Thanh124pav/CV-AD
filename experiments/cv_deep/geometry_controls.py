"""Train/val selected ridge probes: separate ROI appearance from box geometry.
Uses GT projected boxes, so diagnostic only. No oracle trajectory labels used.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
from common import *
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,RidgeClassifier
from sklearn.metrics import balanced_accuracy_score
from report import estimate
CLASSES=['vehicle','pedestrian','bicycle','generic_object','traffic_cone','barrier','czone_sign']
def run():
 meta=[];geometry=[];appearance={3:[],12:[]};targets=[]
 for e in ROWS:
  z=np.load(R/'objects'/f"{e['token']}.npz")
  for j,row in enumerate(z['objects']):
   name=str(z['names'][int(row[0])]);area=np.prod(row[4:6]-row[2:4])
   if name not in CLASSES or area<256 or row[6]>100:continue
   # Native boxes are on 1148 x 672 input pixels.
   x1,y1,x2,y2=row[2:6];w=(x2-x1)/1148;h=(y2-y1)/672
   geometry.append([(x1+x2)/2296,(y1+y2)/1344,w,h,np.log(max(w,1e-5)),np.log(max(h,1e-5)),w/max(h,1e-5),*np.eye(4)[int(row[1])]])
   for d in appearance:appearance[d].append(z[f'roi_{d}'][j])
   targets.append([CLASSES.index(name),row[6],row[7]]);meta.append(dict(token=e['token'],log=e['log'],split=e['split']))
 y=np.asarray(targets);g=np.asarray(geometry);ids={s:np.array([i for i,m in enumerate(meta) if m['split']==s]) for s in ['train','val','test']};train=ids['train'];val=ids['val'];allresults=[];predictions={}
 spaces={'constant':None,'geometry':g}
 for d,x in appearance.items():spaces[f'appearance_d{d}']=np.asarray(x);spaces[f'appearance_geometry_d{d}']=np.concatenate([g,np.asarray(x)],-1)
 for label,x in spaces.items():
  pred=np.empty_like(y);selection={}
  if x is None:
   pred[:,0]=np.bincount(y[train,0].astype(int),minlength=7).argmax();pred[:,1:]=np.median(y[train,1:],axis=0)
  else:
   best=-np.inf
   for alpha in [.1,1,10,100,1000]:
    model=make_pipeline(StandardScaler(),RidgeClassifier(alpha=alpha,class_weight='balanced'));model.fit(x[train],y[train,0]);score=balanced_accuracy_score(y[val,0],model.predict(x[val]))
    if score>best:best=score;selection['class_alpha']=alpha;pred[:,0]=model.predict(x)
   for task in [1,2]:
    best=np.inf
    for alpha in [.1,1,10,100,1000]:
     model=make_pipeline(StandardScaler(),Ridge(alpha=alpha));model.fit(x[train],np.log1p(y[train,task]));p=np.expm1(np.clip(model.predict(x),0,np.log1p(max(y[train,task].max(),1))));score=abs(p[val]-y[val,task]).mean()
     if score<best:best=score;selection[['','distance_alpha','speed_alpha'][task]]=alpha;pred[:,task]=p
  result=dict(input=label,selection=selection,metrics={})
  for split,take in ids.items():
   unique=sorted({meta[i]['token'] for i in take});per=[]
   for token in unique:
    ii=np.array([i for i in take if meta[i]['token']==token]);per.append(dict(token=token,log=meta[ii[0]]['log'],distance_mae_m=float(abs(pred[ii,1]-y[ii,1]).mean()),speed_mae_mps=float(abs(pred[ii,2]-y[ii,2]).mean())))
   result['metrics'][split]=dict(roi_n=len(take),balanced_accuracy=float(balanced_accuracy_score(y[take,0],pred[take,0])),distance_mae=estimate([m['distance_mae_m'] for m in per],[m['log'] for m in per]),speed_mae=estimate([m['speed_mae_mps'] for m in per],[m['log'] for m in per]),per_scene=per)
  allresults.append(result);predictions[label]=pred;print('GEOMETRY_CONTROL',label,result['metrics']['test']['balanced_accuracy'],result['metrics']['test']['distance_mae']['mean'],flush=True)
 comparisons=[]
 for d in [3,12]:
  for reference,intervention in [('geometry',f'appearance_geometry_d{d}'),(f'appearance_d{d}',f'appearance_geometry_d{d}')]:
   for split,take in ids.items():
    scene=[];logs=[]
    for token in sorted({meta[i]['token'] for i in take}):
     ii=np.array([i for i in take if meta[i]['token']==token]);scene.append((abs(predictions[intervention][ii,1]-y[ii,1])-abs(predictions[reference][ii,1]-y[ii,1])).mean());logs.append(meta[ii[0]]['log'])
    comparisons.append(dict(reference=reference,intervention=intervention,split=split,distance_mae_delta=estimate(scene,logs)))
 dump(R/'metrics/geometry_controls.json',dict(results=allresults,comparisons=comparisons,scope='GT-box diagnostic; ridge architecture/input dimensions differ; alpha per task selected on validation only. Constant baseline uses training medians and class majority. CI scene/log based, object samples correlated.'))
 np.savez_compressed(R/'metrics/geometry_controls_pred.npz',target=y,**predictions);print('GEOMETRY_CONTROLS_COMPLETE',flush=True)
if __name__=='__main__':run()
