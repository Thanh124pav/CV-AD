"""Train top-1 / pairwise visual rerankers on W&B-aligned expanded supervision."""
from __future__ import annotations
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN, dump, reserve_global


def metrics(scores, oracle, components, sources):
    import numpy as np
    mask = np.isfinite(oracle)
    scores, oracle, components, sources = scores[mask], oracle[mask], components[mask], sources[mask]
    def accuracy(mask):
        ids = np.flatnonzero(mask)
        if len(ids) < 2:
            return float('nan')
        i, j = np.triu_indices(len(ids), 1)
        dy = oracle[ids[i]] - oracle[ids[j]]
        ds = scores[ids[i]] - scores[ids[j]]
        keep = abs(dy) > 1e-6
        return float(np.where(abs(ds[keep]) < 1e-8, .5, ds[keep] * dy[keep] > 0).mean()) if keep.any() else float('nan')
    top = int(scores.argmax())
    return dict(pdms=float(oracle[top]), regret=float(oracle.max()-oracle[top]),
                invalid=float(components[top, :4].prod() == 0),
                quality=accuracy((sources != 'native') & (components[:, :4].prod(-1) == 1)),
                native=accuracy(sources == 'native'))


def load_data():
    import numpy as np
    import torch
    from src.cv_algorithms.trajectory_reranker import numeric_features
    rows = json.loads((RUN / 'manifest.json').read_text())['scenes']
    # Never open source-test labels in this process.
    result = []
    for index, row in enumerate(r for r in rows if r['split'] != 'test'):
        f = RUN / 'features' / f"{row['token']}.npz"
        if not f.exists():
            raise FileNotFoundError(f)
        with np.load(row['bank']) as bank, np.load(row['oracle']) as oracle, np.load(f) as feat:
            keep = np.isfinite(oracle['oracle'])
            tr = torch.from_numpy(bank['trajectories'][keep]).float()
            ego = torch.from_numpy(bank['ego'][-1]).float()
            original = torch.from_numpy(feat['baseline'][keep]).float()
            logits = torch.from_numpy(feat['logits'][keep]).float()
            result.append(dict(token=row['token'], session=row['session'], log=row['log'], split=row['split'],
                numeric=numeric_features(tr, ego, original, logits),
                global_=torch.from_numpy(feat['global_features']).float(),
                local=torch.from_numpy(feat['local_features'][keep]).half(),
                y=torch.from_numpy(oracle['oracle'][keep]).float(),
                components=torch.from_numpy(oracle['components'][keep]).float(),
                sources=bank['sources'][keep].copy(), original=original,
                native=torch.from_numpy(bank['sources'][keep] == 'native')))
    return result


def aggregate(rows):
    import numpy as np
    return {k: float(np.nanmean([r[k] for r in rows])) for k in ('pdms','regret','invalid','quality','native')}


def evaluate(model, rows, alphas):
    import numpy as np
    import torch
    from src.cv_algorithms.trajectory_reranker import calibrated_blend
    model.eval()
    values = {float(a): [] for a in alphas}
    with torch.inference_mode():
        for row in rows:
            pred = model(row['numeric'].cuda(), row['global_'].cuda(), row['local'].float().cuda())[:, -1].sigmoid().cpu()
            for alpha in alphas:
                scores = calibrated_blend(row['original'], pred, row['original'][row['native']], pred[row['native']], alpha)
                values[float(alpha)].append(dict(token=row['token'], session=row['session'], **metrics(scores.numpy(),row['y'].numpy(), row['components'].numpy(), row['sources'])))
    return {str(a): dict(mean=aggregate(v), per_scene=v) for a,v in values.items()}


def train(args):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.cv_algorithms.trajectory_reranker import VisualTrajectoryReranker
    from run_isp_budget import Monitor
    torch.set_num_threads(4)
    monitor_dir=RUN/'training_monitor'
    monitor_dir.mkdir(exist_ok=True)
    monitor=Monitor(monitor_dir,time.monotonic()+7200)
    monitor.thread.start()
    try:
        reserve_global(torch)
        rows=load_data()
        trainrows=[r for r in rows if r['split']=='train']
        valrows=[r for r in rows if r['split']=='val']
        baseline=aggregate([metrics(r['original'].numpy(),r['y'].numpy(),r['components'].numpy(),r['sources']) for r in valrows])
        alphas=[0.,.05,.1,.2,.35,.5,.75,1.]
        protocol=dict(train_scenes=len(trainrows),val_scenes=len(valrows),test_labels_loaded=False,
            targets='raw oracle PDMS + 8 metric components; listwise expected regret and pairwise quality losses',
            baseline_validation=baseline,alpha_grid=alphas,
            checkpoint_gate='maximize validation selected-oracle PDMS with invalid rate <= baseline and quality/native pair accuracy >= baseline - 0.5 pp; compare gated blended scores',
            hypotheses=['numeric control','visual DINOv2 context + projected trajectory corridor reranker'],
            seeds=[11,23],epochs=args.epochs, selection='validation only; end-to-end validation precedes a single source-test opening')
        dump(RUN/'training_protocol.json',protocol)
        selections=[]
        for visual in (False,True):
            for seed in (11,23):
                torch.manual_seed(seed);np.random.seed(seed)
                name=('visual' if visual else 'numeric')+f'_s{seed}'
                target=RUN/name;target.mkdir(exist_ok=True)
                model=VisualTrajectoryReranker(use_visual=visual,numeric_dim=trainrows[0]['numeric'].shape[-1]).cuda()
                optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
                scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=1e-5)
                rng=np.random.default_rng(seed)
                best=None;best_key=(-math.inf,-math.inf);history=[]
                for epoch in range(1,args.epochs+1):
                    model.train(); losses=[]
                    order=rng.permutation(len(trainrows))
                    for start in range(0,len(order),8):
                        batch=[trainrows[int(i)] for i in order[start:start+8]]
                        optimizer.zero_grad(set_to_none=True)
                        terms=[]
                        for row in batch:
                            y=row['y'].cuda();comp=row['components'].cuda()
                            prediction=model(row['numeric'].cuda(),row['global_'].cuda(),row['local'].float().cuda())
                            logits=prediction[:,-1];p=logits.sigmoid()
                            regression=F.smooth_l1_loss(p,y)
                            component=F.binary_cross_entropy_with_logits(prediction[:,:8],comp.clamp(0,1))
                            teacher=F.softmax(y/.05,dim=0)
                            listwise=-(teacher*F.log_softmax(logits/.5,dim=0)).sum()
                            expected_regret=(F.softmax(logits/.25,dim=0)*(y.max()-y)).sum()
                            valid=torch.where(comp[:,:4].prod(-1)>.5)[0]
                            if len(valid)>1:
                                i=valid[torch.randint(len(valid),(1024,),device='cuda')]
                                j=valid[torch.randint(len(valid),(1024,),device='cuda')]
                                gap=y[i]-y[j];ok=gap.abs()>.005
                                pair=F.softplus(-(logits[i]-logits[j])*gap.sign())[ok].mean() if ok.any() else logits.sum()*0
                            else: pair=logits.sum()*0
                            terms.append(regression+.2*component+.05*listwise+2*expected_regret+.2*pair)
                        loss=torch.stack(terms).mean()
                        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);optimizer.step()
                        losses.append(float(loss.item()))
                    scheduler.step()
                    reserve_global(torch)
                    if monitor.abort.is_set():raise RuntimeError('GPU monitoring failure')
                    if epoch%5==0 or epoch==1 or epoch==args.epochs:
                        validation=evaluate(model,valrows,alphas)
                        eligible=[]
                        for alpha,record in validation.items():
                            m=record['mean']
                            if m['invalid']<=baseline['invalid']+1e-9 and m['quality']>=baseline['quality']-.005 and m['native']>=baseline['native']-.005:
                                eligible.append((m['pdms'],m['quality'],float(alpha)))
                        chosen=max(eligible)
                        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),alpha=chosen[2],metrics=validation[str(chosen[2])]['mean']))
                        key=chosen[:2]
                        if key>best_key:
                            best_key=key;best=dict(name=name,epoch=epoch,alpha=chosen[2],use_visual=visual,
                                numeric_dim=model.numeric_dim,seed=seed,metrics=validation[str(chosen[2])]['mean'])
                            torch.save(dict(state_dict=model.state_dict(),config=best),target/'best.pt')
                            dump(target/'validation.json',validation)
                            dump(target/'selection.json',best)
                        dump(target/'history.json',history)
                        dump(RUN/'status.json',dict(status='training',model=name,epoch=epoch,loss=float(np.mean(losses)),best=best,gpu=monitor.last))
                        print(name,'epoch',epoch,'loss',round(float(np.mean(losses)),5),'chosen',chosen,'best',best['epoch'],flush=True)
                selections.append(best)
                del model,optimizer
        selections.sort(key=lambda x:(x['metrics']['pdms'],x['metrics']['quality']),reverse=True)
        dump(RUN/'ranking_selection.json',dict(selected=selections[0],candidates=selections,baseline_validation=baseline,
            note='Ranking-stage selection only. Final promotion requires independently simulated end-to-end validation. No source-test outcomes used.'))
    finally:
        monitor.stop.set();monitor.thread.join(timeout=9)
        dump(monitor_dir/'gpu_summary.json',monitor.summary())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',type=int,default=40)
    args=parser.parse_args()
    train(args)
