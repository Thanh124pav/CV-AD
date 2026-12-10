"""Matched-capacity frozen feature readouts; selection uses validation only."""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from ranking import new_acc_fast
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,128),nn.ReLU())
        self.out=nn.Sequential(nn.Linear(128+35,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,9))
    def forward(self,global_,local,traj,ego):
        vis=self.net(torch.cat([global_,local],-1))
        if ego.ndim==1: ego=ego.expand(len(traj),-1)
        tau=traj.flatten(-2)/traj.new_tensor([30.,10.,3.14159265]*8)
        eg=ego/ego.new_tensor([10,10,3.14,15,15,4,4,1,1,1,1])
        return self.out(torch.cat([vis,tau,eg],-1))

def features(bank,depth,region):
    n=len(bank['trajectories']);g=np.broadcast_to(bank[f'global_{depth}'],(n,384)).copy()
    if region=='global': l=g.copy()
    elif region=='zero': g=np.zeros_like(g);l=g.copy()
    elif region=='multiscale':
        g=(g+np.broadcast_to(bank['global_3'],g.shape))/2
        l=(bank['local_3'].astype('float32')+bank['local_12'].astype('float32'))/2
    else: l=bank[f'{region}_{depth}'].astype('float32')
    return torch.from_numpy(g).float().cuda(),torch.from_numpy(l).float().cuda()

def read_data(depth,region,required=True):
    manifest=json.loads((P/'data/manifest.json').read_text())['scenes']; rows=[]
    for e in manifest:
        if e['split']=='test': continue
        path=R/'candidate_bank'/f"{e['token']}.npz";oracle=R/'metrics'/f"{e['token']}_oracle.npz"
        if not path.exists() or not oracle.exists():
            if required: raise FileNotFoundError(e['token'])
            continue
        with np.load(path) as b,np.load(oracle) as o:
            g,l=features(b,depth,region)
            keep=np.isfinite(o['oracle']);g=g[keep];l=l[keep]
            rows.append(dict(**e,g=g,l=l,tr=torch.from_numpy(b['trajectories'][keep]).float().cuda(),ego=torch.from_numpy(b['ego'][-1]).float().cuda(),
                             y=torch.from_numpy(o['oracle'][keep]).float().cuda(),components=torch.from_numpy(o['components'][keep]).float().cuda(),
                             sources=b['sources'][keep],baseline=b['baseline'][keep]))
    return rows

def validate(model,rows):
    acc=[];reg=[]
    with torch.no_grad():
        for e in rows:
            pred=model(e['g'],e['l'],e['tr'],e['ego'])[:,-1].cpu().numpy();y=e['y'].cpu().numpy()
            acc.append(new_acc_fast(pred,y,e['sources']));reg.append(float(y.max()-y[pred.argmax()]))
    return float(np.nanmean(acc)),float(np.mean(reg))

def train(depth,region,setting,seed,epochs):
    name=f'd{depth}_{region}_{setting}_s{seed}';ckpt=R/'checkpoints'/f'{name}.pt'
    if ckpt.exists(): print('skip trained',name,flush=True); return
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);rng=np.random.default_rng(seed)
    rows=read_data(depth,region);trainrows=[e for e in rows if e['split']=='train']; valrows=[e for e in rows if e['split']=='val']
    # Test rows are loaded without computing predictions; never consulted for selection.
    model=Head().cuda();opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    best=(-np.inf,np.inf);best_epoch=0;state=None;history=[]
    for epoch in range(epochs):
        model.train(); losses=[]
        for start in range(0,len(trainrows),8):
            batch=rng.permutation(len(trainrows))[:8]
            opt.zero_grad();loss=0
            for idx in batch:
                e=trainrows[idx]
                inds=np.where(e['sources']=='native')[0] if setting=='native' else np.arange(len(e['sources']))
                inds=torch.as_tensor(rng.choice(inds,min(128,len(inds)),replace=False),device='cuda')
                logits=model(e['g'][inds],e['l'][inds],e['tr'][inds],e['ego'])
                y=e['y'][inds];comp=e['components'][inds]
                pairi=torch.randint(len(inds),(2048,),device='cuda');pairj=torch.randint(len(inds),(2048,),device='cuda')
                dy=y[pairi]-y[pairj];ok=dy.abs()>.02
                rank=F.softplus(-(logits[pairi,-1]-logits[pairj,-1])*dy.sign())[ok].mean() if ok.any() else logits.sum()*0
                loss=loss+rank+F.binary_cross_entropy_with_logits(logits[:,-1],y)+.5*F.binary_cross_entropy_with_logits(logits[:,:8],comp)
            loss=loss/len(batch);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(loss.item())
        model.eval();acc,reg=validate(model,valrows)
        history.append(dict(epoch=epoch,val_new_acc=acc,val_regret=reg,loss=float(np.mean(losses))))
        improved=acc>best[0]+1e-5 or (abs(acc-best[0])<=1e-5 and reg<best[1])
        if improved: best=(acc,reg);state=copy.deepcopy(model.state_dict());best_epoch=epoch
        if epoch%5==0: print(name,'epoch',epoch,'val',round(acc,4),'regret',round(reg,4),'best',best_epoch,flush=True)
        if epoch-best_epoch>=15: break
    model.load_state_dict(state)
    # Affine score calibration from training predictions to original score moments.
    with torch.no_grad():
        pred=np.concatenate([model(e['g'],e['l'],e['tr'],e['ego'])[:,-1].cpu().numpy() for e in trainrows]);orig=np.concatenate([e['baseline'] for e in trainrows])
    scale=float(np.std(orig)/max(np.std(pred),1e-6));offset=float(np.mean(orig)-scale*np.mean(pred))
    config=dict(name=name,depth=depth,region=region,setting=setting,seed=seed,best_epoch=best_epoch,val_new_acc=best[0],val_regret=best[1],
                params=sum(p.numel() for p in model.parameters()),scale=scale,offset=offset,train_logs=sorted({e['log'] for e in trainrows}),val_logs=sorted({e['log'] for e in valrows}),history=history)
    torch.save(dict(state_dict=state,config=config),ckpt)
    (R/'configs'/f'{name}.json').write_text(json.dumps(config,indent=2));print('TRAINED',name,best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=80);p.add_argument('--seeds',nargs='+',type=int,default=[2,3,5]);p.add_argument('--settings',nargs='+',default=['expanded','native']);args=p.parse_args()
    for setting in args.settings:
        for seed in args.seeds:
            for depth,region in [(12,'global'),(12,'random'),(12,'local'),(3,'local'),(6,'local'),(9,'local')]: train(depth,region,setting,seed,args.epochs)
    # Validation-only configuration selection per seed/training regime.
    selections={}
    for setting in args.settings:
        for seed in args.seeds:
            choices=[json.loads(p.read_text()) for p in (R/'configs').glob(f'd*_local_{setting}_s{seed}.json')]
            selected=max([c for c in choices if c['depth']<12],key=lambda c:(c['val_new_acc'],-c['val_regret']))
            selections[f'{setting}_s{seed}']=selected['name']
    (R/'configs/selected_depths.json').write_text(json.dumps(selections,indent=2));print('SELECTED',selections,flush=True)
