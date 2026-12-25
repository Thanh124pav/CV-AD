"""Original component confidence/calibration versus raw representation readout.
Six-probability controls do not create or improve visual representations.
"""
from common import *
import head_diagnosis as hd
from scipy.special import expit
from report import estimate
original_load=hd.load;cache=None

def load(mode):
 global cache
 if cache is None:cache=original_load('drivor')
 d={k:v for k,v in cache.items() if k!='features'};features=[];keys=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_progress','time_to_collision_within_bound','comfort']
 for e in ROWS:
  o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");z=np.load(OLD/'metrics'/f"{e['token']}_original_components.npz");keep=np.isfinite(o['oracle']);x=np.zeros((keep.sum(),256),np.float32)
  if mode!='trajectory_only':x[:,:6]=np.stack([z[k][keep] for k in keys],-1)
  features.append(x)
 d['features']={1:torch.tensor(np.stack(features),device='cuda')}
 if mode=='components_only':d['tr']=torch.zeros_like(d['tr']);d['ego']=torch.zeros_like(d['ego'])
 return d

def risk_diagnostics():
 records=[];keys=['no_at_fault_collisions','drivable_area_compliance','driving_direction_compliance','ego_progress','time_to_collision_within_bound','comfort']
 for e in ROWS:
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");z=np.load(OLD/'metrics'/f"{e['token']}_original_components.npz");keep=np.isfinite(o['oracle']);y=o['oracle'][keep];c=o['components'][keep];src=b['sources'][keep];p=np.stack([expit(z[k][keep]) for k in keys],-1);risk=np.log(p[:,:3].clip(1e-8,1))@np.array([10,13,6]);cont=np.log(15*p[:,3]+14*p[:,4]+2*p[:,5]);i,j=np.triu_indices(len(y),1);dy=y[i]-y[j];valid=(src[i]!='native')&(src[j]!='native')&(abs(dy)>1e-6);safe=(np.prod(c[:,:4],axis=-1)==1);within=valid&safe[i]&safe[j];wrong=((risk[i]+cont[i]-risk[j]-cont[j])*dy<0)&within;flipped=wrong&((cont[i]-cont[j])*dy>0)
  for strength in [0,.1,.25,.5,1,2]:
   s=strength*risk+cont;selected=int(s.argmax());records.append(dict(token=e['token'],log=e['log'],split=e['split'],strength=strength,ooc=pair_accuracy(s,y,src),native=pair_accuracy(s[src=='native'],y[src=='native']),regret=float(y.max()-y[selected]),zero=float(np.prod(c[selected,:4])==0),safe_pair_error=float(wrong[within].mean()) if within.any() else np.nan,safe_errors_risk_flip_fraction=float(flipped[wrong].mean()) if wrong.any() else np.nan))
 summary={}
 for split in ['train','val','test']:
  for strength in [0,.1,.25,.5,1,2]:
   rows=[x for x in records if x['split']==split and x['strength']==strength];summary[f'{split}/risk_strength_{strength}']={k:estimate([x[k] for x in rows],[x['log'] for x in rows]) for k in ['ooc','native','regret','zero','safe_pair_error','safe_errors_risk_flip_fraction']}
 dump(R/'metrics/risk_calibration_diagnosis.json',dict(summary=summary,per_scene=records,scope='Fixed risk-weight ablation; both-safe defined by retrospective oracle; no online benefit claim'))
if __name__=='__main__':
 risk_diagnostics();hd.load=load;configs=[]
 for seed in [2,3,5]:
  for objective in ['pair','hardtop','listwise']:
   for mode in ['components_only','components_trajectory','trajectory_only']:
    for width in [0,128,512]:configs.append(dict(name=f'control_{mode}_w{width}_{objective}_s{seed}',model=mode,depth=1,width=width,objective=objective,seed=seed,epochs=160,patience=40))
 dump(R/'configs/component_controls.json',configs);hd.run(configs)
