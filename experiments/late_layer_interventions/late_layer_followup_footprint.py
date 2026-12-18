"""Localize DAC failure to the simulated vehicle footprint, not only centerline."""
from common import *
from oracle_navsim_official_raw_pdms import *
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import EgoAreaIndex
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from shapely.ops import unary_union
from shapely.geometry import Point
import pickle,lzma
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('/mnt/data/thanhpv/CV-AD/runs/cv_deep_20261209');OUT=ROOT/'late_layer_followup_20261211/cem/search_audit';TOKENS=['440aa8c70162595c','8545c805f054510b','388cb61fa0d35738']

def run():
 lookup={e['token']:(root,e) for root in [ROOT/'fresh',ROOT/'fresh_expanded'] for e in json.loads((root/'data/manifest.json').read_text())['scenes']};records=[]
 for token in TOKENS:
  root,e=lookup[token];z=np.load(ROOT/'late_layer_followup_20261211/cem/replication'/f'{token}.npz');cache=pickle.load(lzma.open(root/'metric_cache'/e['log']/'unknown'/token/'metric_cache.pkl','rb'));methods=['original_toad','value_native_calibrated','random_native_calibrated'];ref=get_trajectory_as_array(cache.trajectory,S,cache.ego_state.time_point);states=np.stack([ref]+[get_trajectory_as_array(transform_trajectory(Trajectory(z[method],TrajectorySampling(num_poses=8,interval_length=.5)),cache.ego_state),S,cache.ego_state.time_point) for method in methods]);sim=PDMSimulator(S).simulate_proposals(states,cache.ego_state);sc=PDMScorer(S,CONFIG);traffic=LogReplayTrafficAgents(S);objects=traffic.simulate_environment(sim[1],cache);sc.score_proposals(sim,cache.observation,cache.centerline,cache.route_lane_ids,cache.drivable_area_map,cache.map_parameters,objects,cache.past_human_trajectory);indices=cache.drivable_area_map.get_indices_of_map_type([SemanticMapLayer.ROADBLOCK,SemanticMapLayer.INTERSECTION,SemanticMapLayer.DRIVABLE_AREA,SemanticMapLayer.CARPARK_AREA]);road=unary_union([cache.drivable_area_map._geometries[i] for i in indices]);ego=cache.ego_state.rear_axle;cs,sn=np.cos(ego.heading),np.sin(ego.heading)
  def local(xy):
   xy=np.asarray(xy);dx=xy[...,0]-ego.x;dy=xy[...,1]-ego.y;return np.stack([cs*dx+sn*dy,-sn*dx+cs*dy],axis=-1)
  criticalcorners=sc._ego_coords[2,:,:-1];dist=np.array([[road.distance(Point(*xy)) for xy in corners] for corners in criticalcorners]);worst=int(dist.max(axis=1).argmax());center=local(sc._ego_coords[2,worst,-1]);fig,axs=plt.subplots(1,2,figsize=(12,6))
  for ax in axs:
   parts=list(road.geoms) if hasattr(road,'geoms') else [road]
   for poly in parts:
    xy=local(poly.exterior.coords);ax.fill(xy[:,1],xy[:,0],facecolor='#eeeeee',edgecolor='#777777',lw=.7)
   for idx,(method,color) in enumerate(zip(methods,['green','red','blue']),1):
    coords=local(sc._ego_coords[idx]);ax.plot(coords[:,-1,1],coords[:,-1,0],color=color,label=method)
    for ti in ([worst] if ax is axs[1] else range(0,len(coords),5)):
     poly=np.r_[coords[ti,:-1],coords[ti,:1]];ax.fill(poly[:,1],poly[:,0],facecolor=color,edgecolor=color,alpha=.15)
   ax.set_aspect('equal');ax.set(xlabel='ego lateral (m)',ylabel='ego forward (m)');ax.legend(fontsize=7)
  axs[0].set(xlim=(-15,15),ylim=(-5,65),title='Simulated footprint along the horizon');axs[1].set(xlim=(center[1]-4,center[1]+4),ylim=(center[0]-5,center[0]+5),title=f'Worst clearance at t={worst*.1:.1f}s');fig.suptitle(token+' | DAC uses vehicle corners, not centerline alone');fig.tight_layout();fig.savefig(OUT/f'{token}_footprint.png',dpi=160);plt.close(fig)
  for idx,method in enumerate(methods,1):
   off=sc._ego_areas[idx,:,EgoAreaIndex.NON_DRIVABLE_AREA];corners=sc._ego_coords[idx,:,:-1];outside=np.array([[road.distance(Point(*xy)) for xy in frame] for frame in corners]);records.append(dict(token=token,log=e['log'],method=method,DAC=float(sc._multi_metrics[M.DRIVABLE_AREA,idx]),first_offroad_time_s=float(np.flatnonzero(off)[0]*.1) if off.any() else None,offroad_time_steps=int(off.sum()),max_corner_outside_m=float(outside.max()),centerline_vs_baseline_max_displacement_m=float(np.linalg.norm(sc._ego_coords[idx,:,-1]-sc._ego_coords[1,:,-1],axis=-1).max())))
 dump(OUT/'FOOTPRINT.json',dict(per_scene=records,scope='Same official simulator/scorer geometry; DAC zero if any evaluated vehicle corner is outside every drivable-area polygon at any step. Plot centerline alone can hide footprint violations.'))
 lines=['# Footprint-level explanation of zero DAC','PDMS DAC is a multiplicative binary condition. The centerline can look close to the original trajectory while a vehicle corner crosses the drivable-area boundary. All values use the official simulated footprint.','token | method | DAC | first offroad s | steps offroad | max outside m | max center deviation m','---|---|---:|---:|---:|---:|---:']
 for r in records:lines.append(f'{r["token"]} | {r["method"]} | {r["DAC"]:.0f} | {r["first_offroad_time_s"]} | {r["offroad_time_steps"]} | {r["max_corner_outside_m"]:.4f} | {r["centerline_vs_baseline_max_displacement_m"]:.4f}')
 for token in TOKENS:lines+=['',f'![{token} footprint]({token}_footprint.png)']
 (OUT/'FOOTPRINT.md').write_text('\n'.join(lines)+'\n');print('FOOTPRINT_AUDIT_DONE',flush=True)
if __name__=='__main__':run()
