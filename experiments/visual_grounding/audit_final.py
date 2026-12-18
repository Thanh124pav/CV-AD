import json,collections
from pathlib import Path
import numpy as np
from ranking import rank_metrics
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
# Meaningful metric checks, including oracle/prediction ties and explicitly unlabelled candidates.
a=rank_metrics(np.array([0,1,1,np.nan]),np.array([0,.5,.5,np.nan]),np.array(['native','new','new','new']));assert a['all_pairs']==2 and a['all_oracle_ties']==1 and a['all_acc']==1 and a['regret']==0
b=rank_metrics(np.zeros(3),np.array([0,.5,1.]),np.array(['native','new','new']));assert b['all_acc']==.5 and b['regret']==1
c=rank_metrics(np.arange(3),np.ones(3),np.array(['native','new','new']));assert c['all_pairs']==0 and np.isnan(c['all_acc']) and c['regret']==0
manifest=json.loads((P/'data/manifest.json').read_text());indices=json.loads((R/'configs/labelled_candidate_indices.json').read_text());counts=collections.Counter();max_component_error=0
for e in manifest['scenes']:
 token=e['token'];bank=np.load(R/'candidate_bank'/f'{token}.npz');oracle=np.load(R/'metrics'/f'{token}_oracle.npz');selected=np.array(indices[token]);assert len(bank['trajectories'])==577 and len(selected)==201
 assert len(np.unique(bank['candidate_ids']))==577;assert np.allclose(bank['trajectories'],bank['trajectories40'][:,4::5],atol=1e-6)
 assert np.array_equal(np.where(np.isfinite(oracle['oracle']))[0],selected);assert np.isfinite(oracle['components'][selected]).all();assert oracle['components'].shape==(577,8)
 assert set(bank['generation'][selected][bank['sources'][selected]=='cem'])=={1,2,3,4,5}
 assert collections.Counter(bank['sources'][selected])==dict(native=64,independent=32,cem=40,cem_mean=1,gtrs_native_top64=64)
 counts[e['split']]+=1
 raw=np.load(R/'metrics'/f'{token}_original_components.npz');sig=lambda x:np.exp(-np.logaddexp(0,-x));ls=lambda x:-np.logaddexp(0,-x)
 reconstructed=10*ls(raw['no_at_fault_collisions'])+13*ls(raw['drivable_area_compliance'])+6*ls(raw['driving_direction_compliance'])+np.log(14*sig(raw['time_to_collision_within_bound'])+15*sig(raw['ego_progress'])+2*sig(raw['comfort']))
 error=float(abs(reconstructed-bank['baseline']).max());max_component_error=max(max_component_error,error);assert error<2e-4,error
 for name in ['visual','context','scene_shuffle','original_components']:assert (R/'metrics'/f'{token}_{name}.npz').exists(),(token,name)
 path=R/'downstream'/f'{token}_gtrs_original.npz';assert path.exists() and path.with_name(path.stem+'_oracle.npz').exists()
 with np.load(path) as cem:
  for generation in range(1,6):assert cem[f'gen{generation}_trajectories'].shape==(64,40,3)
assert counts==dict(train=89,val=29,test=39)
roles=manifest['logs'];train={k for k,v in roles.items() if v=='train'};val={k for k,v in roles.items() if v=='val'};test={k for k,v in roles.items() if v=='test'};assert not train&val and not train&test and not val&test
checkpoints=list((R/'checkpoints').glob('*.pt'));assert len(checkpoints)==72
params=collections.defaultdict(set)
for file in (R/'configs').glob('*.json'):
 cfg=json.loads(file.read_text())
 if isinstance(cfg,dict) and 'params' in cfg:params['token' if cfg.get('name','').startswith(('gtrs_','drivor_decoder_')) else 'patch'].add(cfg['params'])
assert all(len(v)==1 for v in params.values()),params
assert not any(v['pass_validation'] for v in json.loads((R/'configs/integration_gates.json').read_text()).values())
result=dict(status='passed',scenes=dict(counts),canonical_labels=157*201,shared_candidates=157*577,trained_heads=len(checkpoints),matched_parameter_counts={k:list(v) for k,v in params.items()},original_component_recomposition_max_abs_error=max_component_error,metric_tie_checks='passed',split_disjointness='passed',downstream_generations='5x64 preserved',oracle_per_candidate_equivalence='3 official calls per scene, asserted during generation')
(R/'metrics/final_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
