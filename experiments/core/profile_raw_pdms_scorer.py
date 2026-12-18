import json,pickle,lzma,time
import numpy as np
from oracle_toad_raw_pdms import R,OLD,evaluate,PDMScorer,PDMSimulator
for cls,names in [(PDMScorer,['_reset','_calculate_ego_area','_calculate_no_at_fault_collision','_calculate_drivable_area_compliance','_calculate_traffic_light_compliance','_calculate_driving_direction_compliance','_calculate_progress','_calculate_ttc','_calculate_lane_keeping','_calculate_history_comfort','_aggregate_pdm_scores']),(PDMSimulator,['simulate_proposals'])]:
 for name in names:
  original=getattr(cls,name)
  def wrapper(self,*args,_func=original,_name=name,**kw):
   t=time.monotonic();out=_func(self,*args,**kw);print(_name,round(time.monotonic()-t,4),flush=True);return out
  setattr(cls,name,wrapper)
p=next((R/'v2_cache_paths').glob('*.json'));token=p.stem;cache=pickle.load(lzma.open(json.loads(p.read_text())['metric_cache'],'rb'));bank=np.load(OLD/'cross_bank'/f'{token}_gtrs.npz');ids=json.loads((R/'configs/labelled_candidate_indices.json').read_text())[token]
print('PROFILE',token,len(ids),flush=True);t=time.monotonic();evaluate(cache,bank['trajectories40'][ids],check=True);print('TOTAL',time.monotonic()-t,flush=True)
