"""CV diagnostics: annotated-ROI feature matching/association, class/depth/motion probes.
GT-box-assisted association is not end-to-end tracking. No detection mAP claim.
"""
from common import *
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score,f1_score
from scipy.optimize import linear_sum_assignment
CLASSES=['vehicle','pedestrian','bicycle','generic_object','traffic_cone','barrier','czone_sign']

def correspondence():
 records=[];cache={e['token']:dict(np.load(R/'objects'/f"{e['token']}.npz")) for e in ROWS}
 def match(e,g,mode,depth):
  a,b=cache[e['token']],cache[g['token']];oa,ob=a['objects'],b['objects']
  if len(oa)==0 or len(ob)==0:return
  fa=F.normalize(torch.tensor(a[f'roi_{depth}'].astype('float32'),device='cuda'),dim=-1);fb=F.normalize(torch.tensor(b[f'roi_{depth}'].astype('float32'),device='cuda'),dim=-1)
  sims=(fa@fb.T).cpu().numpy();ta=a['tracks'][oa[:,0].astype(int)];tb=b['tracks'][ob[:,0].astype(int)];ca=a['names'][oa[:,0].astype(int)];cb=b['names'][ob[:,0].astype(int)]
  valid=oa[:,1,None]!=ob[None,:,1] if mode=='cross_view' else oa[:,1,None]==ob[None,:,1]
  positive=(ta[:,None]==tb[None,:]) & (ta[:,None]!='') & valid
  for setting in ['all','same_class']:
   gallery=valid & ((ca[:,None]==cb[None,:]) if setting=='same_class' else True)
   for qi in range(len(oa)):
    pos=positive[qi]&gallery[qi];neg=~positive[qi]&gallery[qi]
    if not pos.any() or not neg.any():continue
    sc=np.where(gallery[qi],sims[qi],-np.inf);best=int(np.argmax(sc));pm=float(sims[qi,pos].max());nm=float(sims[qi,neg].max())
    records.append(dict(token=e['token'],gallery_token=g['token'],log=e['log'],split=e['split'],mode=mode,depth=depth,gallery=setting,query=int(qi),correct=float(positive[qi,best]),chance=float(pos.sum()/gallery[qi].sum()),margin=pm-nm,distance=float(oa[qi,6]),speed=float(oa[qi,7]),area=float(np.prod(oa[qi,4:6]-oa[qi,2:4])),category=str(ca[qi]),gallery_count=int(gallery[qi].sum())))
  if mode=='temporal':
   for cam in range(4):
    ia=np.where(oa[:,1]==cam)[0];ib=np.where(ob[:,1]==cam)[0]
    if len(ia)==0 or len(ib)==0:continue
    rr,cc=linear_sum_assignment(-sims[np.ix_(ia,ib)])
    assigned=(ta[ia[rr]]==tb[ib[cc]]) & (ta[ia[rr]]!='')
    records.append(dict(token=e['token'],gallery_token=g['token'],log=e['log'],split=e['split'],mode='temporal_hungarian',depth=depth,gallery='all',correct=float(assigned.mean()),count=int(len(assigned)),matched_gt=int(assigned.sum())))
 for i,e in enumerate(ROWS):
  status('feature_correspondence',scene=i,total=len(ROWS))
  later=sorted([g for g in ROWS if g['log']==e['log'] and g['index']>e['index']],key=lambda g:g['index'])
  for d in [3,6,9,12]:
   match(e,e,'cross_view',d)
   if later and later[0]['index']-e['index']<=24:match(e,later[0],'temporal',d)
 dump(R/'metrics/correspondence.json',records)
 print('CORRESPONDENCE_COMPLETE',len(records),flush=True)
 return cache

class Probe(nn.Module):
 def __init__(self,width):
  super().__init__();self.net=nn.Linear(384,9) if width==0 else nn.Sequential(nn.Linear(384,width),nn.GELU(),nn.Linear(width,width),nn.GELU(),nn.Linear(width,9))
 def forward(self,x):return self.net(x)

def probes(cache):
 metadata=[];xx={d:[] for d in [3,6,9,12]};yy=[]
 for e in ROWS:
  b=cache[e['token']];o=b['objects'];idx=o[:,0].astype(int)
  for j,row in enumerate(o):
   name=str(b['names'][idx[j]])
   if name not in CLASSES:continue
   area=np.prod(row[4:6]-row[2:4])
   if area<256 or row[6]>100:continue
   metadata.append(dict(token=e['token'],log=e['log'],split=e['split'],category=name,area=float(area),distance=float(row[6]),speed=float(row[7])))
   yy.append([CLASSES.index(name),np.log1p(row[6])/4,np.log1p(row[7])/3])
   for d in xx:xx[d].append(b[f'roi_{d}'][j])
 y=torch.tensor(yy,dtype=torch.float32,device='cuda');ids={s:torch.tensor([i for i,e in enumerate(metadata) if e['split']==s],device='cuda') for s in ['train','val','test']}
 dump(R/'configs/probe_roi_metadata.json',metadata)
 counts=torch.bincount(y[ids['train'],0].long(),minlength=7).float();weights=(counts.sum()/counts.clamp_min(1)).sqrt();weights=weights/weights.mean()
 for depth in xx:
  raw=torch.tensor(np.asarray(xx[depth]),device='cuda',dtype=torch.float32);mean=raw[ids['train']].mean(0);std=raw[ids['train']].std(0).clamp_min(.01);x=(raw-mean)/std
  for width in [0,128,512]:
   for seed in [2,3,5]:
    name=f'probe_d{depth}_w{width}_s{seed}';target=R/'metrics'/f'{name}.json'
    if target.exists():continue
    status('semantic_geometry_probes',config=name,roi_count=len(metadata));torch.manual_seed(seed);model=Probe(width).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);best=np.inf;history=[];beststate=None;last=0
    for epoch in range(100):
     model.train();perm=ids['train'][torch.randperm(len(ids['train']),device='cuda')];losses=[]
     for start in range(0,len(perm),1024):
      take=perm[start:start+1024];p=model(x[take]);loss=F.cross_entropy(p[:,:7],y[take,0].long(),weight=weights)+F.smooth_l1_loss(p[:,7:],y[take,1:]);opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
     model.eval()
     with torch.no_grad():
      take=ids['val'];p=model(x[take]);v=float(F.cross_entropy(p[:,:7],y[take,0].long(),weight=weights)+F.smooth_l1_loss(p[:,7:],y[take,1:]))
     history.append(dict(epoch=epoch,train_loss=float(np.mean(losses)),val_loss=v))
     if v<best-1e-5:best=v;beststate={k:t.detach().clone() for k,t in model.state_dict().items()};last=epoch
     if epoch-last>=15:break
    model.load_state_dict(beststate);model.eval()
    with torch.no_grad():pred=model(x).cpu().numpy()
    tar=y.cpu().numpy();results={}
    for split,take in ids.items():
     ii=take.cpu().numpy();actual=tar[ii,0].astype(int);pc=pred[ii,:7].argmax(-1)
     results[split]=dict(count=len(ii),balanced_accuracy=float(balanced_accuracy_score(actual,pc)),macro_f1=float(f1_score(actual,pc,labels=list(range(7)),average='macro',zero_division=0)),distance_mae_m=float(abs(np.expm1(np.clip(pred[ii,7]*4,0,7))-np.expm1(tar[ii,1]*4)).mean()),speed_mae_mps=float(abs(np.expm1(np.clip(pred[ii,8]*3,0,5))-np.expm1(tar[ii,2]*3)).mean()))
    dump(target,dict(depth=depth,width=width,seed=seed,classes=CLASSES,selection_epoch=last,history=history,metrics=results));np.savez_compressed(R/'metrics'/f'{name}_pred.npz',pred=pred,target=tar)
    torch.save(dict(state_dict=beststate,mean=mean.cpu(),std=std.cpu(),classes=CLASSES),R/'checkpoints'/f'{name}.pt');print('PROBE_COMPLETE',name,results['test'],flush=True)
if __name__=='__main__':
 torch.set_num_threads(4)
 while len(list((R/'objects').glob('*.npz')))<len(ROWS):time.sleep(5)
 c=correspondence();probes(c);status('correspondence_probes_complete')
