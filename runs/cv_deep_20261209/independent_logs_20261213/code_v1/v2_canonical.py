"""NAVSIM-v2 single-stage raw PDMS, no two-frame continuation, no human filter.
Uses official TOAD-v2 PDMScorer + log replay and exact pair-reference normalization.
Not EPDMS. Selected before held-out ranking outcomes were inspected.
"""
import os,sys,json,pickle,time,concurrent.futures,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
P=Path('/mnt/data/thanhpv/CV-AD');OLD=P/'runs/toad_visual_grounding_20261209_0143';R=P/'runs/toad_visual_grounding_20261209_0143_v2';D=P/'data'
sys.path.insert(0,str(P/'NAVSIM-official'))
from navsim.common.dataclasses import Scene,SensorConfig,Trajectory
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer,PDMScorerConfig
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as M,WeightedMetricIndex as W
from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
from navsim.evaluate.pdm_score import pdm_score,get_trajectory_as_array,transform_trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
S=TrajectorySampling(num_poses=40,interval_length=.1)
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CONFIG=PDMScorerConfig(human_penalty_filter=False)
def evaluate(cache,trajs,check=True):
 sim=PDMSimulator(S);sc=PDMScorer(S,CONFIG);traffic=LogReplayTrafficAgents(S)
 ref=get_trajectory_as_array(cache.trajectory,S,cache.ego_state.time_point)
 states=np.stack([ref]+[get_trajectory_as_array(transform_trajectory(Trajectory(t,TrajectorySampling(num_poses=len(t),interval_length=4./len(t))),cache.ego_state),S,cache.ego_state.time_point) for t in trajs])
 simulated=sim.simulate_proposals(states,cache.ego_state)
 objects=traffic.simulate_environment(simulated[1],cache)
 result=sc.score_proposals(simulated,cache.observation,cache.centerline,cache.route_lane_ids,cache.drivable_area_map,cache.map_parameters,objects,cache.past_human_trajectory)
 multi=sc._multi_metrics.copy();weighted=sc._weighted_metrics.copy();raw=sc._progress_raw.copy();prod=multi.prod(0)
 denom=np.maximum(raw[0]*prod[0],raw[1:]*prod[1:])
 progress=np.where(denom>5,np.clip(raw[1:]/np.maximum(denom,1e-12),0,1),1.)
 weighted[W.PROGRESS,1:]=progress
 weights=sc._config.weighted_metrics_array.copy();weights[W.TWO_FRAME_EXTENDED_COMFORT]=0
 scores=prod[1:]*(weighted[:,1:]*weights[:,None]).sum(0)/weights.sum()
 comp=np.stack([multi[M.NO_COLLISION,1:],multi[M.DRIVABLE_AREA,1:],multi[M.DRIVING_DIRECTION,1:],multi[M.TRAFFIC_LIGHT_COMPLIANCE,1:],progress,weighted[W.TTC,1:],weighted[W.LANE_KEEPING,1:],weighted[W.HISTORY_COMFORT,1:]],-1)
 if check:
  for index in [0,len(trajs)//2,len(trajs)-1]:
   direct,_=pdm_score(cache,Trajectory(trajs[index],TrajectorySampling(num_poses=len(trajs[index]),interval_length=4./len(trajs[index]))),S,PDMSimulator(S),PDMScorer(S,CONFIG),LogReplayTrafficAgents(S))
   assert np.isclose(direct['pdm_score'].iloc[0],scores[index],atol=1e-7),(index,direct['pdm_score'].iloc[0],scores[index])
 return dict(oracle=scores,components=comp,progress_raw=raw[1:],pdm_reference_progress=raw[0])
def process_log(log):
 manifest=json.loads((D/'manifest.json').read_text());frames=pickle.load(open(D/'logs'/f'{log}.pkl','rb'));processor=MetricCacheProcessor(str(D/'metric_cache_v2'),False,S)
 for e in [e for e in manifest['scenes'] if e['log']==log]:
  token=e['token'];target=R/'metrics'/f'{token}_oracle.npz'
  take=np.array(json.loads((R/'configs/labelled_candidate_indices.json').read_text())[token])
  existing=R/'cross_bank'/f'{token}_oracle.npz'
  reusable=None
  if existing.exists():
   try:
    with np.load(existing) as z:
     if 'labelled_indices' in z.files and np.array_equal(z['labelled_indices'],take) and target.exists(): continue
     if len(z['oracle'])==577: reusable={k:z[k] for k in z.files}
   except Exception: pass
  start=time.monotonic();i=e['index'];scene=Scene.from_scene_dict_list(frames[i-3:i+11],D/'sensor_blobs',4,10,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],'nuplan-maps-v1.0')
  cache=processor.compute_metric_cache(scenario);cache.file_path.parent.mkdir(parents=True,exist_ok=True);cache.dump()
  cross=np.load(OLD/'cross_bank'/f'{token}_gtrs.npz')
  if reusable is None:
   selected=evaluate(cache,cross['trajectories40'][take]);out={}
   for key,value in selected.items():
    if key in ['oracle','components','progress_raw']:
     full=np.full((len(cross['trajectories40']),)+value.shape[1:],np.nan);full[take]=value;out[key]=full
    else:out[key]=value
  else:
   out=reusable
   for key in ['oracle','components','progress_raw']:
    full=np.full_like(out[key],np.nan);full[take]=out[key][take];out[key]=full
  out['labelled_indices']=take
  np.savez_compressed(R/'cross_bank'/f'{token}_oracle.npz',**out)
  bank=np.load(OLD/'candidate_bank'/f'{token}.npz');primary=dict(out)
  for k,name in [('anchor','native_selected_oracle'),('toad','original_toad_oracle')]:
   dist=np.abs(bank['trajectories']-bank[k]).max((1,2));idx=int(dist.argmin());assert dist[idx]<1e-5;primary[name]=primary['oracle'][idx]
  np.savez_compressed(target,**primary)
  (R/'v2_cache_paths'/f'{token}.json').write_text(json.dumps({'metric_cache':str(cache.file_path)}))
  print('V2 ORACLE',token,e['split'],round(time.monotonic()-start,2),'seconds; official single-stage checks passed',flush=True)
if __name__=='__main__':
 manifest=json.loads((D/'manifest.json').read_text())
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(process_log,manifest['logs']))
 print('V2 ORACLES COMPLETE',flush=True)
