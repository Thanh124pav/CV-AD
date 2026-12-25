"""Paired fresh-generator CEM evaluation of learned A, then official PDMS."""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,CAMS,SCORE_KEYS,dump,reserve_global
SEEDS=(2,3,5)


def rows(split):
    return [r for r in json.loads((RUN/'manifest.json').read_text())['scenes'] if r['split']==split]


def configurations(args):
    return [json.loads(Path(path).read_text()) for path in args.candidate_files]


def predict(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from src.utils.paths import add_experiment_paths
    add_experiment_paths(ROOT)
    from build_bank import load_model,corridor_weights,pooled_features,dcs
    from navsim.agents.utils import cem_utils as cu
    from src.cv_algorithms.trajectory_reranker import numeric_features
    from algorithm_a_runtime import Adapter
    from run_isp_budget import Monitor
    torch.set_num_threads(4)
    monitor=Monitor(args.output_dir,time.monotonic()+3600)
    monitor.thread.start()
    try:
        reserve_global(torch)
        configs=configurations(args)
        adapters={c['name']:Adapter(c) for c in configs}
        methods=['original']+list(adapters)
        entries=rows(args.split)
        model=load_model().eval().requires_grad_(False)
        capture={}
        scorer_hook=model.scorer.register_forward_hook(lambda m,a,o:capture.update(o[0]))
        memory_hook=model.image_backbone.register_forward_hook(lambda m,a,o:capture.update(memory=o))
        vit=model.image_backbone.model.lora_vit
        def patch_hook(m,a,o):
            y=F.layer_norm(o,(o.shape[-1],));gh,gw=vit.patch_embed.grid_size
            z=y[:,16+vit.num_prefix_tokens:].reshape(4,gh,gw,-1).permute(0,3,1,2)
            capture['patches']=F.adaptive_avg_pool2d(z,(12,21)).flatten(2).transpose(1,2)
        ph=vit.blocks[-1].register_forward_hook(patch_hook)
        mean=torch.tensor([.485,.456,.406])[None,:,None,None]
        std=torch.tensor([.229,.224,.225])[None,:,None,None]
        def load_input(entry):
            bank=np.load(entry['bank'])
            raw=np.stack([np.array(Image.open(entry['images'][c]).convert('RGB').resize((1148,672))).transpose(2,0,1) for c in CAMS])
            image=((torch.from_numpy(raw).float()/255-mean)/std)[None].cuda()
            ego=torch.from_numpy(bank['ego']).float()[None].cuda()
            return image,ego,bank

        @torch.inference_mode()
        def pipeline(image,ego,bank,method,seed):
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.cuda.synchronize()
            begin=time.perf_counter()
            native_output=model({'image':image,'ego_status':ego})
            native=native_output['proposals'];memory=capture['memory'];patches=capture['patches']
            global_=patches.flatten(0,1).float().mean(0)
            ego_token=model.hist_encoding(ego[:,-1])[:,None]
            adapter=adapters.get(method)
            def raw_score(tr):
                base=model._score_trajectories(tr,memory,ego_token)[0]
                if adapter is None:return base,None
                logits=torch.stack([capture[k][0] for k in SCORE_KEYS],-1)
                numeric=numeric_features(tr[0],ego[0,-1],base,logits)
                if not adapter.needs_local:
                    local=torch.zeros((len(base),384),device='cuda')
                else:
                    weights=corridor_weights(tr[0],bank['ks'],bank['rts'])
                    _,local,_=pooled_features(patches,weights)
                pred=adapter.predict(numeric,global_,local)
                return base,pred
            native_base,native_pred=raw_score(native)
            def score(tr):
                base,pred=raw_score(tr)
                return (base if adapter is None else adapter.blend(base,pred,native_base,native_pred))[None]
            native_scores=native_base if adapter is None else adapter.blend(native_base,native_pred,native_base,native_pred)
            anchor=native[0,int(native_scores.argmax())][None]
            torch.cuda.synchronize();after_native=time.perf_counter()
            speed,pa,pw=dcs._boundary_from_ego_status(ego,.5)
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            cem,cs,_=cu.cem_optimize(score,native,speed,pa,pw,init_traj=anchor,
                num_iterations=5,num_samples=64,num_elites=8,dt=.5,comfort_weight=.05,anchor_weight=.5)
            anchor_score=score(anchor[:,None]).squeeze(1)-.05*cu.comfort_cost_from_traj(anchor[:,None],speed,pa,pw,.5).squeeze(1)
            use_cem=cs>anchor_score
            selected=torch.where(use_cem[:,None,None],cem,anchor)
            tr=selected[0].cpu().numpy();torch.cuda.synchronize();end=time.perf_counter()
            return tr,dict(native_stage_ms=(after_native-begin)*1000,search_ms=(end-after_native)*1000,
                           rgb_to_plan_ms=(end-begin)*1000,use_cem=bool(use_cem.item()))

        protocol=dict(split=args.split,n_scenes=len(entries),n_sessions=len({r['session'] for r in entries}),
            methods=methods,seeds=list(SEEDS),candidates=configs,
            pipeline='same camera images -> fresh native generator -> A rescores native proposals and chooses anchor -> CEM 5x64 elite8 -> symmetric vote -> official PDMS',
            input='current four-camera RGB, ego history, fixed camera calibration and proposed trajectories; no oracle outcomes or teacher ROIs',
            latency='batch1 warm RGB already on GPU -> CPU trajectory; includes backbone/generator/A/CEM/vote; excludes offline image loading and oracle simulation',
            scope='raw single-stage NAVSIM-v2 PDMS, replay traffic, human filter disabled; not multi-step closed-loop or EPDMS',
            history='source-test previously used in historical experiments; held out from all fitting and selection in this new A run')
        dump(args.output_dir/'protocol.json',protocol)
        image,ego,bank=load_input(rows('train')[0])
        for _ in range(2):
            for method in methods:pipeline(image,ego,bank,method,SEEDS[0])
        folder=args.output_dir/'predictions';folder.mkdir(exist_ok=True)
        with (args.output_dir/'timings.jsonl').open('w',buffering=1) as log:
            for index,entry in enumerate(entries):
                image,ego,bank=load_input(entry)
                names=[];trajectories=[]
                for si,seed in enumerate(SEEDS):
                    rotate=(index+si)%len(methods)
                    for method in methods[rotate:]+methods[:rotate]:
                        tr,timing=pipeline(image,ego,bank,method,seed)
                        names.append(f'{method}_seed{seed}');trajectories.append(tr)
                        log.write(json.dumps(dict(token=entry['token'],session=entry['session'],method=method,seed=seed,**timing))+'\n')
                target=folder/f"{entry['token']}.npz"
                with target.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,names=np.array(names),trajectories=np.array(trajectories))
                target.with_suffix('.partial').replace(target)
                reserve_global(torch)
                if monitor.abort.is_set():raise RuntimeError('GPU monitoring failed')
                dump(args.output_dir/'status.json',dict(status='predicting',scenes_done=index+1,total=len(entries),gpu=monitor.last))
                if (index+1)%10==0:print('E2E_PREDICT',args.split,index+1,len(entries),flush=True)
        for h in [scorer_hook,memory_hook,ph]:h.remove()
        dump(args.output_dir/'predictions_frozen.json',dict(
            prediction_sha256={r['token']:hashlib.sha256((folder/f"{r['token']}.npz").read_bytes()).hexdigest() for r in entries}))
    finally:
        monitor.stop.set();monitor.thread.join(timeout=9)
        dump(args.output_dir/'gpu_summary.json',monitor.summary())


def one_oracle(task):
    output,entry=task
    import lzma,pickle
    import numpy as np
    from src.utils.paths import add_experiment_paths
    add_experiment_paths(ROOT)
    from oracle_navsim_official_raw_pdms import evaluate
    output=Path(output)
    path=output/'predictions'/f"{entry['token']}.npz"
    frozen=json.loads((output/'predictions_frozen.json').read_text())['prediction_sha256']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen[entry['token']]
    cachepath=Path(entry['source_root'])/'metric_cache'/entry['log']/'unknown'/entry['token']/'metric_cache.pkl'
    if not cachepath.exists():
        with np.load(entry['oracle']) as z:cachepath=Path(str(z['metric_cache_path']))
    with lzma.open(cachepath,'rb') as f:cache=pickle.load(f)
    with np.load(path) as z:
        result=evaluate(cache,z['trajectories'],check=True)
        with (output/'oracle'/f"{entry['token']}.npz").open('wb') as f:
            np.savez_compressed(f,names=z['names'],**result)
    return entry['token']


def oracle(args):
    from concurrent.futures import ProcessPoolExecutor,as_completed
    from multiprocessing import get_context
    (args.output_dir/'oracle').mkdir(exist_ok=True)
    entries=rows(args.split)
    dump(args.output_dir/'outcome_opening.json',dict(frozen_manifest_sha256=hashlib.sha256((args.output_dir/'predictions_frozen.json').read_bytes()).hexdigest()))
    with ProcessPoolExecutor(max_workers=2,mp_context=get_context('spawn')) as pool:
        jobs=[pool.submit(one_oracle,(str(args.output_dir),entry)) for entry in entries]
        for i,future in enumerate(as_completed(jobs)):
            future.result()
            if (i+1)%10==0:print('E2E_ORACLE',args.split,i+1,len(entries),flush=True)


def report(args):
    import numpy as np
    from evaluate_isp_end_to_end import report as unused
    protocol=json.loads((args.output_dir/'protocol.json').read_text())
    methods=protocol['methods'];records=[]
    for entry in rows(args.split):
        with np.load(args.output_dir/'oracle'/f"{entry['token']}.npz") as z:
            for method in methods:
                ii=[i for i,name in enumerate(z['names']) if str(name).rsplit('_seed',1)[0]==method]
                assert len(ii)==3
                scores=z['oracle'][ii];components=z['components'][ii]
                records.append(dict(token=entry['token'],session=entry['session'],log=entry['log'],method=method,
                    pdms=float(scores.mean()),invalid=float((components[:,:4].prod(-1)==0).mean()),
                    collision_fail=float((components[:,0]<1).mean()),dac_fail=float((components[:,1]<1).mean()),
                    progress=float(components[:,4].mean()),ttc=float(components[:,5].mean()),comfort=float(components[:,7].mean())))
    base={r['token']:r for r in records if r['method']=='original'}
    timings=[json.loads(x) for x in (args.output_dir/'timings.jsonl').read_text().splitlines()]
    summary={}
    for method in methods:
        rs=[r for r in records if r['method']==method];groups=sorted({r['session'] for r in rs})
        d=np.array([r['pdms']-base[r['token']]['pdms'] for r in rs])
        ss=np.array([sum(v for r,v in zip(rs,d) if r['session']==g) for g in groups])
        nn=np.array([sum(r['session']==g for r in rs) for g in groups])
        draw=np.random.default_rng(20261225).integers(len(groups),size=(4000,len(groups)))
        boot=ss[draw].sum(1)/nn[draw].sum(1)
        tt=[r['rgb_to_plan_ms'] for r in timings if r['method']==method]
        summary[method]=dict(n_scenes=len(rs),n_sessions=len(groups),pdms=float(np.mean([r['pdms'] for r in rs])),
            invalid=float(np.mean([r['invalid'] for r in rs])),delta=float(d.mean()),session_ci95=np.percentile(boot,[2.5,97.5]).tolist(),
            wins_ties_losses=[int((d>1e-8).sum()),int((abs(d)<=1e-8).sum()),int((d< -1e-8).sum())],
            median_ms=float(np.median(tt)),p95_ms=float(np.percentile(tt,95)))
    dump(args.output_dir/'results.json',dict(summary=summary,per_scene=records,protocol=protocol))
    lines=[f'# Algorithm A: end-to-end {args.split}','',
        '| Method | PDMS ×100 ↑ | Δ | Session CI95 | Invalid | RGB→plan median/p95 ms |',
        '|---|---:|---:|---:|---:|---:|']
    for name,v in summary.items():
        ci=v['session_ci95']
        lines.append(f"| {name} | {v['pdms']*100:.3f} | {v['delta']*100:+.3f} | [{ci[0]*100:+.3f}, {ci[1]*100:+.3f}] | {v['invalid']*100:.2f}% | {v['median_ms']:.2f}/{v['p95_ms']:.2f} |")
    lines+=['','Three paired seeds, mean within each scene before paired session bootstrap. NAVSIM-v2 raw single-stage PDMS with log replay; not multi-step closed-loop or EPDMS. Model selection uses validation only. RGB-on-GPU latency excludes offline IO and oracle simulation. Source-test has historical outcome exposure in earlier studies.','']
    (args.output_dir/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps(summary,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['val','test'],required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--candidate-files',nargs='+',required=True)
    p.add_argument('--phase',choices=['all','predict','oracle','report'],default='all')
    args=p.parse_args();args.output_dir=args.output_dir.resolve()
    if args.phase!='all':
        {'predict':predict,'oracle':oracle,'report':report}[args.phase](args);return
    args.output_dir.mkdir(parents=True,exist_ok=False)
    try:
        with (args.output_dir/'pipeline.log').open('w',buffering=1) as log:
            for phase in ['predict','oracle','report']:
                command=[sys.executable,'-u',str(Path(__file__).resolve()),'--split',args.split,'--output-dir',str(args.output_dir),
                    '--phase',phase,'--candidate-files',*args.candidate_files]
                print('START',args.split,phase,flush=True)
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
        dump(args.output_dir/'status.json',dict(status='completed'))
    except BaseException as error:
        dump(args.output_dir/'status.json',dict(status='failed',error=repr(error)));raise


if __name__=='__main__':main()
