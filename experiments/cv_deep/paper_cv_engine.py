"""Camera-factorized frozen scorer with validated image-space interventions."""
from common import *
from build_bank import load_model,image_input
from decision_confidence_interventions import gaussian,KEYS
from top5_visual_features import diverse_ids
import torch.nn.functional as F
import itertools,hashlib
OUT=R/'paper_visual_interactions_20261211'

class Engine:
 def __init__(self,model,e,bank):
  self.model=model;self.e=e;self.bank=bank;self.image,self.ks,self.rts=image_input(e);self.tr=torch.tensor(bank['trajectories'],device='cuda')[None];ego=torch.tensor(bank['ego'][-1],device='cuda')[None];self.et=model.hist_encoding(ego)[:,None];self.mean=torch.tensor([.485,.456,.406],device='cuda')[None,None,:,None,None];self.std=torch.tensor([.229,.224,.225],device='cuda')[None,None,:,None,None];self.rgb=(self.image*self.std+self.mean).clamp(0,1);self.blur={s:gaussian(self.rgb,s) for s in [1.5,3,7]};self.capture={};self.hook=model.scorer.register_forward_hook(lambda m,a,x:self.capture.update(x[0]));self.encoder=model.image_backbone;self.original_memory=self.encoder(self.image,model.scene_embeds);self.parts=[self.encoder(self.image[:,c:c+1],model.scene_embeds[:,c:c+1]) for c in range(4)];self.memory=torch.cat(self.parts,1);self.clean,self.cleanlogit=self.score(self.memory);original,_=self.score(self.original_memory);self.factorization_error=float(abs(original-self.clean).max());assert self.factorization_error<5e-4,self.factorization_error
  self.ids=diverse_ids(bank['trajectories'],self.clean);self.scale=max(float(self.clean[self.ids].std()),1e-3);self.cache={};self.evaluations=0
 def score(self,memory):
  s=self.model._score_trajectories(self.tr,memory,self.et)[0];co=torch.stack([self.capture[k][0] for k in KEYS],-1);return s.cpu().numpy(),co.cpu().numpy()
 def rect(self,c,x,y,side):
  return dict(camera=int(c),x=int(x),y=int(y),side=int(side))
 def mask(self,r):
  side=r['side'];t=torch.arange(side,device='cuda');f=torch.minimum((t+1)/min(3,side//4),(side-t)/min(3,side//4)).clamp(0,1);return f[:,None]*f[None]
 def edit(self,regions,amounts,sigma=3):
  # Positive visibility sharpens; negative visibility blurs. Cache each camera's
  # independent memory so other camera pixels/features remain fixed.
  parts=self.parts.copy();energy=0.;keys=[]
  for cam in range(4):
   rs=[(r,float(a)) for r,a in zip(regions,amounts) if r['camera']==cam and a!=0]
   if not rs:continue
   key=(cam,sigma,tuple((r['x'],r['y'],r['side'],a) for r,a in rs));keys.append(key)
   if key in self.cache:parts[cam]=self.cache[key];continue
   gate=torch.zeros((1,1,1,672,1148),device='cuda')
   for r,a in rs:gate[0,0,0,r['y']:r['y']+r['side'],r['x']:r['x']+r['side']]+=a*self.mask(r)
   raw=self.rgb[:,cam:cam+1]+gate*(self.rgb[:,cam:cam+1]-self.blur[sigma][:,cam:cam+1]);changed=raw.clamp(0,1);im=self.image[:,cam:cam+1]+(changed-self.rgb[:,cam:cam+1])/self.std;parts[cam]=self.encoder(im,self.model.scene_embeds[:,cam:cam+1]);self.cache[key]=parts[cam]
  self.evaluations+=1;return self.score(torch.cat(parts,1))
 def response(self,s):
  d=s[self.ids]-self.clean[self.ids];return float(np.sqrt(np.mean((d-d.mean())**2))/self.scale)
 def close(self):self.hook.remove();self.cache.clear()

def full_grid(side=56):
 ys=list(range(0,672-side+1,side));xs=list(range(0,1148-side+1,side))
 if ys[-1]!=672-side:ys.append(672-side)
 if xs[-1]!=1148-side:xs.append(1148-side)
 return [dict(camera=c,x=x,y=y,side=side) for c in range(4) for y in ys for x in xs]

def disjoint_pick(regions,potential,k=5):
 chosen=[]
 for i in np.argsort(potential,kind='stable')[::-1]:
  r=regions[int(i)]
  if all(r['camera']!=regions[j]['camera'] or r['x']>=regions[j]['x']+regions[j]['side'] or regions[j]['x']>=r['x']+r['side'] or r['y']>=regions[j]['y']+regions[j]['side'] or regions[j]['y']>=r['y']+r['side'] for j in chosen):chosen.append(int(i))
  if len(chosen)==k:return chosen
 raise ValueError('Insufficient nonoverlapping features')

@torch.inference_mode()
def benchmark():
 from decision_confidence_interventions import cohort
 torch.set_num_threads(4);root,e=cohort()[0];b=np.load((OLD if root is None else root)/'candidate_bank'/f"{e['token']}.npz");model=load_model().eval().requires_grad_(False);eng=Engine(model,e,b);t=time.time();values=[]
 for r in full_grid()[:100]:
  s,co=eng.edit([r],[-.5]);values.append(s)
 OUT.mkdir(exist_ok=True);dump(OUT/'BENCHMARK.json',dict(single_camera_seconds_per_intervention=(time.time()-t)/100,factorization_score_error=eng.factorization_error,full_grid_windows=len(full_grid()),token=e['token']));print((OUT/'BENCHMARK.json').read_text(),flush=True);eng.close()

if __name__=='__main__':benchmark()
