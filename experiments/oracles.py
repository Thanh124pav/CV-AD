"""Candidate-independent official NAVSIM-v1 PDMS against fixed PDM reference.
Batched geometry with exact per-pair progress recomposition, checked vs pdm_score.
"""
import concurrent.futures, json, lzma, pickle, sys, time, traceback
from pathlib import Path
import numpy as np
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143'
sys.path.insert(0,'/home/thanhpv/autonomous driving/navsim-v1.1')
from navsim.common.dataclasses import Trajectory
from navsim.evaluate.pdm_score import transform_trajectory,get_trajectory_as_array,pdm_score
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex as M, WeightedMetricIndex as W
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
SAMPLE=TrajectorySampling(num_poses=40,interval_length=.1)
TRAJ_SAMPLE=TrajectorySampling(num_poses=8,interval_length=.5)
def evaluate_paths(cache,trajectories,check=False):
    sim=PDMSimulator(SAMPLE); scorer=PDMScorer(SAMPLE)
    ref=get_trajectory_as_array(cache.trajectory,SAMPLE,cache.ego_state.time_point)
    states=np.stack([ref]+[get_trajectory_as_array(transform_trajectory(Trajectory(t,TrajectorySampling(num_poses=len(t),interval_length=4./len(t))),cache.ego_state),SAMPLE,cache.ego_state.time_point) for t in trajectories])
    simulated=sim.simulate_proposals(states,cache.ego_state)
    scores=scorer.score_proposals(simulated,cache.observation,cache.centerline,cache.route_lane_ids,cache.drivable_area_map)
    multi=scorer._multi_metrics.copy(); weighted=scorer._weighted_metrics.copy(); raw=scorer._progress_raw.copy()
    prod=multi.prod(0); effective=raw*prod
    denom=np.maximum(effective[0],effective[1:])
    prog=np.where(denom>5,effective[1:]/np.maximum(denom,1e-12),(prod[1:]>0).astype(float))
    weighted[W.PROGRESS,1:]=prog
    weights=scorer._config.weighted_metrics_array
    pdms=prod[1:]*(weighted[:,1:]*weights[:,None]).sum(0)/weights.sum()
    components=np.stack([multi[M.NO_COLLISION,1:],multi[M.DRIVABLE_AREA,1:],weighted[W.PROGRESS,1:],weighted[W.TTC,1:],weighted[W.COMFORTABLE,1:],weighted[W.DRIVING_DIRECTION,1:]],-1)
    if check:
        for i in sorted(set([0,len(trajectories)//2,len(trajectories)-1])):
            direct=pdm_score(cache,Trajectory(trajectories[i],TrajectorySampling(num_poses=len(trajectories[i]),interval_length=4./len(trajectories[i]))),SAMPLE,PDMSimulator(SAMPLE),PDMScorer(SAMPLE))
            assert np.isclose(direct.score,pdms[i],atol=1e-7),(i,direct.score,pdms[i])
    return dict(oracle=pdms,components=components,progress_raw=raw[1:],pdm_reference_progress=raw[0],bank_normalized_scores=scores[1:])
def process(path):
    token=path.stem;t=time.monotonic()
    e=json.loads((R/'inputs'/f'{token}.json').read_text())
    with lzma.open(e['metric_cache'],'rb') as f: cache=pickle.load(f)
    bank=np.load(path)
    result=evaluate_paths(cache,bank['trajectories'],check=True)
    selected=evaluate_paths(cache,np.stack([bank['anchor'],bank['toad']]))
    result['native_selected_oracle']=selected['oracle'][0]; result['original_toad_oracle']=selected['oracle'][1]
    np.savez_compressed(R/'metrics'/f'{token}_oracle.npz',**result)
    return token,round(time.monotonic()-t,2),len(result['oracle'])
if __name__=='__main__':
    count=len(list((R/'metrics').glob('*_oracle.npz'))); total=len(json.loads((P/'data/manifest.json').read_text())['scenes'])
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        while count<total:
            paths=[p for p in (R/'candidate_bank').glob('*.npz') if not (R/'metrics'/f'{p.stem}_oracle.npz').exists()]
            if not paths: time.sleep(10);continue
            for token,seconds,n in pool.map(process,paths):
                count+=1;print('ORACLE',count,token,n,'seconds',seconds,'verified against official per-candidate pdm_score',flush=True)
    print('ORACLE COMPLETE',count,flush=True)
