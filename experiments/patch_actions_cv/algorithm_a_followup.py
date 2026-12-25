"""Complete neural validation, freeze A by e2e validation, and open source-test once."""
from __future__ import annotations
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,dump


def wait_file(path,timeout=7200):
    deadline=time.monotonic()+timeout
    while not path.is_file():
        if time.monotonic()>deadline:raise TimeoutError(path)
        time.sleep(10)


def run_script(script,*args):
    command=[sys.executable,'-u',str(Path(__file__).resolve().parent/script),*map(str,args)]
    subprocess.run(command,check=True,timeout=7200)


def finalize_ranking(config):
    import numpy as np
    import torch
    from algorithm_a_runtime import Adapter
    from src.cv_algorithms.trajectory_reranker import numeric_features
    from train_algorithm_a import metrics,aggregate
    torch.set_num_threads(4)
    adapter=Adapter(config,device='cpu')
    records=[]
    for row in json.loads((RUN/'manifest.json').read_text())['scenes']:
        if row['split']!='test':continue
        with np.load(row['bank']) as bank,np.load(row['oracle']) as oracle,np.load(RUN/'features'/f"{row['token']}.npz") as f:
            keep=np.isfinite(oracle['oracle'])
            original=torch.from_numpy(f['baseline'][keep]).float()
            native=torch.from_numpy(bank['sources'][keep]=='native')
            numeric=numeric_features(torch.from_numpy(bank['trajectories'][keep]).float(),torch.from_numpy(bank['ego'][-1]).float(),original,torch.from_numpy(f['logits'][keep]).float())
            p=adapter.predict(numeric,torch.from_numpy(f['global_features']).float(),torch.from_numpy(f['local_features'][keep]).float())
            scores=adapter.blend(original,p,original[native],p[native])
            for method,ss in [('original',original),('A',scores)]:
                value=metrics(ss.numpy(),oracle['oracle'][keep],oracle['components'][keep],bank['sources'][keep])
                records.append(dict(token=row['token'],session=row['session'],method=method,
                    oracle_top1_hit=float(value['regret']<=1e-6),within_one_pdms_point=float(value['regret']<=.01),**value))
    summary={name:aggregate([r for r in records if r['method']==name]) for name in ['original','A']}
    for name in summary:
        for key in ['oracle_top1_hit','within_one_pdms_point']:
            summary[name][key]=float(np.mean([r[key] for r in records if r['method']==name]))
    # Undefined within-scene pair metrics are represented as JSON null.
    for record in records:
        for k,v in list(record.items()):
            if isinstance(v,float) and not np.isfinite(v):record[k]=None
    dump(RUN/'test_bank_ranking.json',dict(summary=summary,per_scene=records,selected=config))
    return summary


def main():
    wait_file(RUN/'ranking_selection.json')
    run_script('select_algorithm_a_ensembles.py')
    candidates=json.loads((RUN/'neural_e2e_candidates.json').read_text())['selected']
    run_script('evaluate_algorithm_a.py','--split','val','--output-dir',RUN/'e2e_val_neural',
               '--candidate-files',*[RUN/c['name']/'selection.json' for c in candidates])
    wait_file(RUN/'e2e_val_gbdt/results.json')
    all_candidates=[]
    for folder in ['e2e_val_gbdt','e2e_val_neural']:
        result=json.loads((RUN/folder/'results.json').read_text())
        base=result['summary']['original']
        for config in result['protocol']['candidates']:
            value=result['summary'][config['name']]
            all_candidates.append(dict(config=config,e2e_validation=value,
                passes_invalid_gate=value['invalid']<=base['invalid']+1e-9))
    eligible=[c for c in all_candidates if c['passes_invalid_gate']]
    chosen=max(eligible or all_candidates,key=lambda c:c['e2e_validation']['pdms'])
    if not eligible or chosen['e2e_validation']['delta']<=0:
        dump(RUN/'needs_validation_search.json',dict(all_candidates=all_candidates,
            reason='No learned candidate improved end-to-end validation with no higher invalid rate; source-test remains unopened'))
        raise RuntimeError('Additional validation-only algorithm search required before source-test')
    config=chosen['config']
    dump(RUN/'final_selection.json',dict(selected=config,e2e_validation=chosen['e2e_validation'],
        all_candidates=all_candidates,selection='maximum e2e validation PDMS subject to no higher invalid rate; no source-test outcomes used',
        source_test_opened=False))
    dump(RUN/'final_config.json',config)
    print('FINAL_FROZEN',config['name'],chosen['e2e_validation'],flush=True)
    # Freeze model files before any labels of this run's source-test are accessed.
    paths=list((RUN/config['name']).glob('*.pt'))+list((RUN/config['name']).glob('*.joblib'))
    if config.get('kind')=='ensemble':
        for member in config['members']:paths.append(RUN/member['name']/'best.pt')
    if config.get('kind')=='lightgbm':paths.append(Path(config['pca_path']))
    dump(RUN/'source_test_precommit.json',dict(config_sha256=hashlib.sha256((RUN/'final_config.json').read_bytes()).hexdigest(),
        model_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        selection_basis='W&B validation ranking and fresh CEM official PDMS only',n_source_test=150))
    run_script('evaluate_algorithm_a.py','--split','test','--output-dir',RUN/'e2e_test',
               '--candidate-files',RUN/'final_config.json')
    ranking=finalize_ranking(config)
    e2e=json.loads((RUN/'e2e_test/results.json').read_text())
    value=e2e['summary'][config['name']];base=e2e['summary']['original']
    dump(RUN/'FINAL_RESULTS.json',dict(selected=config,bank_ranking=ranking,e2e_test=e2e['summary'],
        goal_met_on_this_cohort=value['pdms']>base['pdms'] and ranking['A']['pdms']>ranking['original']['pdms'],
        scope='150 session-held-out source-test scenes, 3 paired seeds; historically inspected cohort, not a newly collected blind test; single-stage PDMS, not EPDMS/closed-loop'))
    lines=['# Algorithm A — trained on expanded W&B-aligned supervision','',
        '623 train / 194 validation / 150 source-test, recording sessions disjoint. Final model selected using validation ranking and independently simulated end-to-end validation only.','',
        f"Selected: **{config['name']}**, alpha={config['alpha']}. Inputs are current images via frozen DrivoR visual descriptors, ego/history and candidate kinematics; no oracle values or oracle-selected image regions at inference.",'',
        '| Metric | Original | A |','|---|---:|---:|']
    for name,key,scale in [('Bank top-1 selected oracle ×100','pdms',100),('Bank oracle top-1 hit %','oracle_top1_hit',100),('Bank within 1 PDMS point of oracle %','within_one_pdms_point',100),('Bank regret','regret',1),('Bank quality ranking %','quality',100),('Bank native ranking %','native',100),('Bank invalid %','invalid',100)]:
        lines.append(f"| {name} | {ranking['original'][key]*scale:.4f} | {ranking['A'][key]*scale:.4f} |")
    for name,key,scale in [('E2E PDMS ×100','pdms',100),('E2E invalid %','invalid',100),('RGB→plan median ms','median_ms',1),('RGB→plan p95 ms','p95_ms',1)]:
        lines.append(f"| {name} | {base[key]*scale:.4f} | {value[key]*scale:.4f} |")
    ci=value['session_ci95']
    lines+=['',f"E2E paired delta: {value['delta']*100:+.4f} PDMS points; recording-session bootstrap CI95 [{ci[0]*100:+.4f}, {ci[1]*100:+.4f}].",'',
        'Three seeds are averaged inside each scene before uncertainty estimation. Both branches regenerate native proposals, choose their own scorer-based anchor, and run the same CEM 5×64 / 8 elites with matched seeds. This is NAVSIM-v2 raw single-stage PDMS with log-replay traffic, not multi-step closed-loop or EPDMS. Source-test has prior exposure in historical studies; model selection for this run did not use its outcomes.','',
        'Latency starts with normalized current camera inputs resident on GPU and ends with the selected trajectory copied to CPU. It includes frozen backbone/native generation, learned reranker, CEM and symmetric anchor vote; excludes offline file loading and oracle simulation. GPU occupancy includes the reusable allocator cache; other pre-existing GPU processes were left running.','']
    (RUN/'REPORT.md').write_text('\n'.join(lines))
    tracked=ROOT/'reports/visual_interventions/algorithm_a_expanded_20261225.md'
    tracked.write_text('\n'.join(lines)+'\n[Full results](../../runs/algorithm_a_20261225/FINAL_RESULTS.json)\n')
    dump(RUN/'status.json',dict(status='completed',selected=config['name'],goal_met_on_this_cohort=value['pdms']>base['pdms'] and ranking['A']['pdms']>ranking['original']['pdms']))
    print('FINAL_RESULTS',json.dumps(dict(bank=ranking,e2e=e2e['summary'])),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        dump(RUN/'followup_error.json',dict(error=repr(error)));raise
