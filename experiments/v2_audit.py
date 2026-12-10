import os,sys,json,pickle,traceback
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143';D=P/'data';sys.path.insert(0,str(P/'TOAD'))
from navsim.common.dataclasses import Scene,SensorConfig,Trajectory
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.traffic_agents_policies.log_replay_traffic_agents import LogReplayTrafficAgents
from navsim.evaluate.pdm_score import pdm_score
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
import numpy as np
s=TrajectorySampling(num_poses=40,interval_length=.1)
e=json.loads((D/'manifest.json').read_text())['scenes'][0];i=e['index'];frames=pickle.load(open(D/'logs'/f"{e['log']}.pkl",'rb'))
scene=Scene.from_scene_dict_list(frames[i-3:i+11],D/'sensor_blobs',4,10,SensorConfig.build_no_sensors());scenario=NavSimScenario(scene,os.environ['NUPLAN_MAPS_ROOT'],'nuplan-maps-v1.0')
cache=MetricCacheProcessor(str(D/'metric_cache_v2'),False,s).compute_metric_cache(scenario)
tr=np.load(R/'candidate_bank'/f"{e['token']}.npz")['anchor']
result=pdm_score(cache,Trajectory(tr,TrajectorySampling(num_poses=8,interval_length=.5)),s,PDMSimulator(s),PDMScorer(s),LogReplayTrafficAgents(s))
print('V2 AUDIT RESULT',result,flush=True)
