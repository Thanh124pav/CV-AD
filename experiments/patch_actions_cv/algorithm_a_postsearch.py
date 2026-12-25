"""A2: keep original CEM fixed, then conservatively rerank its actual proposals."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,PAPER,EXPANDED,CAMS,SCORE_KEYS,dump,reserve_global
OUT=RUN/'postsearch'
SEEDS=(2,3,5)


def entries(split):
    return [r for r in json.loads((OUT/'manifest.json').read_text())['scenes'] if r['split']==split]


def prepare():
    old=json.loads((RUN/'manifest.json').read_text())
    lookup={}
    for root in (PAPER,EXPANDED):
        for row in json.loads((root/'data/manifest.json').read_text())['scenes']:lookup[row['token']]=row
    data=[]
    for row in old['scenes']:
        if row['split'] in ['train','val']:data.append(dict(row,raw=lookup[row['token']]))
    used={r['session'] for r in old['scenes']}
    for raw in json.loads((PAPER/'data/manifest.json').read_text())['scenes']:
        if raw['split']!='test':continue
        session=raw['log'].split('_veh-')[0]+'_veh-'+raw['log'].split('_veh-')[1].split('_')[0]
        assert session not in used
        data.append(dict(token=raw['token'],split='confirmation',log=raw['log'],session=session,raw=raw,
            source_root=str(PAPER),bank=str(PAPER/'banks'/f"{raw['token']}.npz"),
            oracle=str(PAPER/'oracle/test'/f"{raw['token']}.npz")))
    configs=[json.loads((RUN/name/'selection.json').read_text()) for name in ['gbdt_regression','gbdt_rank','numeric_ensemble','visual_ensemble']]
    policies=[]
    for c in configs:
        for alpha in [.2,.5,1.]:
            for tolerance in [0.,.02,.05]:
                for margin in [0.,.01]:
                    name=f"{c['name']}_a{alpha}_r{tolerance}_m{margin}".replace('.','p')
                    policies.append(dict(name=name,head=c['name'],alpha=alpha,risk_tolerance=tolerance,min_predicted_gain=margin))
    dump(OUT/'manifest.json',dict(scenes=data,counts={s:sum(r['split']==s for r in data) for s in ['train','val','confirmation']},
        confirmation='150 paper source-test scenes /29 recording sessions; disjoint from W&B train, validation and A1 source-test; historically inspected in old studies, not opened in current A2 selection'))
    dump(OUT/'search_protocol.json',dict(heads=configs,policies=policies,seeds=list(SEEDS),
        policy='Frozen original generator, original native anchor and unchanged original CEM; pool native64 + 5x64 samples + converged mean + original selected plan; rerank only after search. Baseline plan always eligible.',
        selection='maximum validation PDMS with invalid <= original and mean PDMS > both original and original-score pool argmax; source confirmation remains unopened',
        controls=['original','pool_original'],input_layout='canonical contiguous NCHW via build_bank.image_input',
        motivation='A1 boosted bank ranking but did not improve its source-test CEM and increased invalid; reduce scorer-induced search shift without changing learned weights. A2 confirmation uses a distinct session-disjoint cohort.'))
    print('A2_PREPARED',len(policies),'policies',flush=True)


def select_scores(torch,base,logits,pred,native_base,native_pred,reference,policy):
    from src.cv_algorithms.trajectory_reranker import calibrated_blend
    score=calibrated_blend(base,pred,native_base,native_pred,policy['alpha'])
    risk=logits[:,:4].sigmoid()
    allowed=((risk[reference]-risk).max(-1).values<=policy['risk_tolerance']) & (pred-pred[reference]>=policy['min_predicted_gain'])
    allowed[reference]=True
    return score.masked_fill(~allowed,-1e6)


def predict(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.utils.paths import add_experiment_paths
    add_experiment_paths(ROOT)
    from build_bank import image_input,load_model,corridor_weights,pooled_features,dcs
    from navsim.agents.utils import cem_utils as cu
    from algorithm_a_runtime import Adapter
    from src.cv_algorithms.trajectory_reranker import numeric_features
    from run_isp_budget import Monitor
    torch.set_num_threads(4)
    protocol=json.loads((OUT/'search_protocol.json').read_text())
    policies=protocol['policies'] if args.split=='val' else [json.loads((OUT/'selected_policy.json').read_text())]
    used_heads={p['head'] for p in policies}
    configs=[c for c in protocol['heads'] if c['name'] in used_heads]
    folder=OUT/args.split;folder.mkdir(exist_ok=False)
    monitor=Monitor(folder,time.monotonic()+3600);monitor.thread.start()
    try:
        reserve_global(torch)
        adapters={c['name']:Adapter(c) for c in configs}
        model=load_model().eval().requires_grad_(False)
        capture={}
        hs=model.scorer.register_forward_hook(lambda m,a,o:capture.update(o[0]))
        hm=model.image_backbone.register_forward_hook(lambda m,a,o:capture.update(memory=o))
        vit=model.image_backbone.model.lora_vit
        def hook(m,a,o):
            y=F.layer_norm(o,(o.shape[-1],));gh,gw=vit.patch_embed.grid_size
            z=y[:,16+vit.num_prefix_tokens:].reshape(4,gh,gw,-1).permute(0,3,1,2)
            capture['patches']=F.adaptive_avg_pool2d(z,(12,21)).flatten(2).transpose(1,2)
        hp=vit.blocks[-1].register_forward_hook(hook)
        (folder/'predictions').mkdir();(folder/'bank_predictions').mkdir()
        methods=['original','pool_original']+[p['name'] for p in policies]
        dump(folder/'protocol.json',dict(methods=methods,policies=policies,heads=configs,split=args.split,
            pipeline=protocol['policy'],scope='NAVSIM-v2 raw single-stage PDMS, replay traffic; not multi-step closed-loop or EPDMS'))
        replay=[]
        def head_outputs(tr,mem,patches,et,ego,bank):
            base=model._score_trajectories(tr[None],mem,et)[0]
            logits=torch.stack([capture[k][0] for k in SCORE_KEYS],-1)
            numeric=numeric_features(tr,ego[0,-1],base,logits)
            weights=corridor_weights(tr,bank['ks'],bank['rts'])
            global_,local,_=pooled_features(patches,weights)
            preds={name:a.predict(numeric,global_,local) for name,a in adapters.items()}
            return base,logits,preds
        with torch.inference_mode(),(folder/'timings.jsonl').open('w',buffering=1) as timing:
            for index,row in enumerate(entries(args.split)):
                image,_,_=image_input(row['raw']);assert image.is_contiguous()
                bank=np.load(row['bank']);ego=torch.from_numpy(bank['ego']).float()[None].cuda()
                names=[];trajs=[]
                for seed in SEEDS:
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.synchronize();begin=time.perf_counter()
                    native_out=model({'image':image,'ego_status':ego})
                    native=native_out['proposals'];anchor=native_out['trajectory']
                    memory=capture['memory'];patches=capture['patches'];et=model.hist_encoding(ego[:,-1])[:,None]
                    score=lambda tr:model._score_trajectories(tr,memory,et)
                    speed,pa,pw=dcs._boundary_from_ego_status(ego,.5)
                    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);trace=[]
                    cem,cs,_=cu.cem_optimize(score,native,speed,pa,pw,init_traj=anchor,num_iterations=5,num_samples=64,num_elites=8,trace=trace)
                    asc=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,pa,pw,.5).squeeze(1)
                    chosen=torch.where((cs>asc)[:,None,None],cem,anchor)
                    torch.cuda.synchronize();after_search=time.perf_counter()
                    sampled=[t['samples_traj'][0].cuda() for t in trace if 'samples_traj' in t]
                    assert len(sampled)==5
                    pool=torch.cat([native[0],*sampled,cem[0][None],chosen[0][None]],0)
                    reference=len(pool)-1
                    base,logits,preds=head_outputs(pool,memory,patches,et,ego,bank)
                    picks=[reference,int(base.argmax())]
                    for policy in policies:
                        p=preds[policy['head']]
                        ss=select_scores(torch,base,logits,p,base[:64],p[:64],reference,policy)
                        picks.append(int(ss.argmax()))
                    selected=pool[torch.tensor(picks,device='cuda')].cpu().numpy()
                    torch.cuda.synchronize();end=time.perf_counter()
                    for method,tr in zip(methods,selected):names.append(f'{method}_seed{seed}');trajs.append(tr)
                    timing.write(json.dumps(dict(token=row['token'],seed=seed,search_ms=(after_search-begin)*1000,
                        all_rerank_ms=(end-after_search)*1000,n_heads=len(adapters),n_policies=len(policies)))+'\n')
                    if seed==2:replay.append(dict(token=row['token'],max_error=float(abs(selected[0]-bank['toad']).max())))
                if args.split=='confirmation':
                    tr=torch.from_numpy(bank['trajectories']).float().cuda()
                    base,logits,preds=head_outputs(tr,memory,patches,et,ego,bank)
                    with (folder/'bank_predictions'/f"{row['token']}.npz").open('wb') as f:
                        np.savez_compressed(f,baseline=base.cpu().numpy(),logits=logits.cpu().numpy(),prediction=preds[policies[0]['head']].cpu().numpy())
                with (folder/'predictions'/f"{row['token']}.npz").open('wb') as f:np.savez_compressed(f,names=np.array(names),trajectories=np.array(trajs))
                reserve_global(torch)
                if monitor.abort.is_set():raise RuntimeError('VRAM monitor failed')
                dump(folder/'status.json',dict(status='predicting',scenes_done=index+1,total=len(entries(args.split)),gpu=monitor.last))
                if (index+1)%10==0:print('A2_PREDICT',args.split,index+1,flush=True)
        for h in [hs,hm,hp]:h.remove()
        dump(folder/'baseline_replay.json',replay)
        dump(folder/'predictions_frozen.json',dict(prediction_sha256={r['token']:hashlib.sha256((folder/'predictions'/f"{r['token']}.npz").read_bytes()).hexdigest() for r in entries(args.split)}))
    finally:
        monitor.stop.set();monitor.thread.join(timeout=9);dump(folder/'gpu_summary.json',monitor.summary())


def one_oracle(task):
    folder,row=task
    import numpy as np,lzma,pickle
    from src.utils.paths import add_experiment_paths
    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate
    folder=Path(folder);path=folder/'predictions'/f"{row['token']}.npz"
    frozen=json.loads((folder/'predictions_frozen.json').read_text())['prediction_sha256']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen[row['token']]
    cachepath=Path(row['source_root'])/'metric_cache'/row['log']/'unknown'/row['token']/'metric_cache.pkl'
    if not cachepath.exists():
        with np.load(row['oracle']) as z:cachepath=Path(str(z['metric_cache_path']))
    with lzma.open(cachepath,'rb') as f:cache=pickle.load(f)
    with np.load(path) as z:
        tr=z['trajectories'];_,indices,inverse=np.unique(tr.reshape(len(tr),-1),axis=0,return_index=True,return_inverse=True)
        unique=evaluate(cache,tr[indices],check=True)
        result={k:(v[inverse] if isinstance(v,np.ndarray) and v.ndim and len(v)==len(indices) else v) for k,v in unique.items()}
        with (folder/'oracle'/f"{row['token']}.npz").open('wb') as f:np.savez_compressed(f,names=z['names'],**result)
    return row['token']


def oracle(args):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from multiprocessing import get_context
    folder=OUT/args.split;(folder/'oracle').mkdir()
    dump(folder/'outcome_opening.json',dict(frozen_manifest_sha256=hashlib.sha256((folder/'predictions_frozen.json').read_bytes()).hexdigest()))
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        tasks=[pool.submit(one_oracle,(str(folder),r)) for r in entries(args.split)]
        for i,t in enumerate(as_completed(tasks)):
            t.result()
            if (i+1)%20==0:print('A2_ORACLE',args.split,i+1,flush=True)


def report(args):
    import evaluate_algorithm_a as evaluator
    evaluator.rows=lambda split:entries(split)
    args.output_dir=OUT/args.split
    evaluator.report(args)


def choose():
    result=json.loads((OUT/'val/results.json').read_text());summary=result['summary']
    pool=summary['pool_original'];original=summary['original']
    policies=json.loads((OUT/'search_protocol.json').read_text())['policies']
    eligible=[p for p in policies if summary[p['name']]['invalid']<=original['invalid']+1e-9 and summary[p['name']]['pdms']>max(original['pdms'],pool['pdms'])]
    if not eligible:
        dump(OUT/'NO_VALIDATED_MODEL.json',dict(reason='No policy beat both original and pool_original without higher invalid on validation'))
        raise RuntimeError('No positive A2 validation policy')
    selected=max(eligible,key=lambda p:summary[p['name']]['pdms'])
    dump(OUT/'selected_policy.json',selected)
    dump(OUT/'confirmation_precommit.json',dict(selected=selected,validation=summary[selected['name']],
        n_confirmation=150,selection='validation only; no confirmation oracle outcomes opened',
        policy_sha256=hashlib.sha256((OUT/'selected_policy.json').read_bytes()).hexdigest()))
    print('A2_FROZEN',selected,summary[selected['name']],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['all','prepare','predict','oracle','report','choose'],default='all')
    p.add_argument('--split',choices=['val','confirmation'],default='val');args=p.parse_args()
    if args.phase!='all':
        {'prepare':prepare,'predict':predict,'oracle':oracle,'report':report,'choose':choose}[args.phase](args) if args.phase in ['predict','oracle','report'] else {'prepare':prepare,'choose':choose}[args.phase]()
        return
    OUT.mkdir(exist_ok=False)
    try:
        with (OUT/'pipeline.log').open('w',buffering=1) as log:
            for phase,split in [('prepare','val'),('predict','val'),('oracle','val'),('report','val'),('choose','val'),('predict','confirmation'),('oracle','confirmation'),('report','confirmation')]:
                print('A2_START',phase,split,flush=True)
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase,'--split',split],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
        dump(OUT/'status.json',dict(status='completed'))
    except BaseException as error:
        dump(OUT/'status.json',dict(status='failed',error=repr(error)));raise


if __name__=='__main__':main()
