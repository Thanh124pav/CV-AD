"""Official NAVSIM-v1 metric-cache creation, with sensors disabled (CPU)."""
import json, os, pickle, sys, time, traceback, concurrent.futures
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD'); R=P/'runs/toad_visual_grounding_20261209_0143'; D=P/'data'
sys.path.insert(0,'/home/thanhpv/autonomous driving/navsim-v1.1')
from navsim.common.dataclasses import Scene, AgentInput, SensorConfig
from navsim.planning.scenario_builder.navsim_scenario import NavSimScenario
from navsim.planning.metric_caching.metric_cache_processor import MetricCacheProcessor
import numpy as np
MAPS=Path('/home/thanhpv/autonomous driving/planwam-data/maps')
_manifest=json.loads((D/'manifest.json').read_text())
(R/'inputs').mkdir(exist_ok=True)
def process_log(log):
    frames=pickle.load(open(D/'logs'/f'{log}.pkl','rb'))
    processor=MetricCacheProcessor(str(D/'metric_cache'),True)
    result=[]
    for e in [s for s in _manifest['scenes'] if s['log']==log]:
        token=e['token']; t=time.monotonic()
        try:
            i=e['index']; chunk=frames[i-3:i+11]
            scene=Scene.from_scene_dict_list(chunk,D/'sensor_blobs',4,10,SensorConfig.build_no_sensors())
            inp=scene.get_agent_input()
            ego=np.stack([np.concatenate([s.ego_pose,s.ego_velocity,s.ego_acceleration,s.driving_command]) for s in inp.ego_statuses]).astype('float32')
            np.savez_compressed(R/'inputs'/f'{token}.npz',ego=ego)
            # Copy cache by symlink only where exact original token already exists.
            old=Path('/home/thanhpv/autonomous driving/planwam-data/metric_cache')/log/'unknown'/token/'metric_cache.pkl'
            scenario=NavSimScenario(scene,str(MAPS),'nuplan-maps-v1.0')
            entry=processor.compute_metric_cache(scenario)
            row={**e,'metric_cache':str(entry.file_name),'map':frames[i]['map_location']}
            (R/'inputs'/f'{token}.json').write_text(json.dumps(row))
            result.append(row); print('cached',token,log,round(time.monotonic()-t,2),flush=True)
        except Exception:
            traceback.print_exc()
    return result
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(process_log,_manifest['logs']))
    rows=[e for group in outputs for e in group]
    (R/'configs/real_ready.json').write_text(json.dumps(rows,indent=2))
    print('REAL CACHE READY',len(rows),'/',len(_manifest['scenes']),flush=True)
