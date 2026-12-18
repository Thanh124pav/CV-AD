"""Direct history-only CV intervention; separate from future forecasting supervision."""
from gradient_heads import *
from build_bank import corridor_weights
class CueHead(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(299,128),nn.GELU(),nn.Linear(128,64),nn.GELU(),nn.Linear(64,9))
 def forward(self,query,tr,ego,cv):return self.net(torch.cat([F.layer_norm(query,(256,)),tr,ego[:,None].expand(-1,tr.shape[1],-1),cv],-1))
def run():
 torch.set_num_threads(2);deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'))
 while not ((G/'cache_full.json').exists() and (G/'dense_cache.json').exists()) and time.time()<deadline:time.sleep(10)
 if time.time()>deadline:return
 rank=load('drivor');donors=json.loads((OLD/'configs/scene_shuffle_donors.json').read_text());fields={};banks={};keeps={};cv=[];shift=[];shuffled=[]
 for e in ROWS:
  t=e['token'];z=np.load(G/'cache_full'/f'{t}.npz');cue=np.load(G/'dense'/f'{t}_cues.npz');past=z['past_gradient'].transpose(0,2,3,1);field=np.concatenate([past,cue['flow']/20,cue['photometric_It'][...,None],np.linalg.norm(past[...,1:3],axis=-1,keepdims=True)],-1);fields[t]=field.reshape(1008,7);b=np.load(OLD/'candidate_bank'/f'{t}.npz');banks[t]={k:b[k] for k in ['trajectories','ks','rts','sources']};keeps[t]=np.isfinite(np.load(OLD/'metrics'/f'{t}_oracle.npz')['oracle'])
 for e in ROWS:
  t=e['token'];b=banks[t];keep=keeps[t];weights=corridor_weights(torch.from_numpy(b['trajectories'][keep]).cuda(),b['ks'],b['rts']).flatten(1).cpu().numpy();count=weights.sum(1,keepdims=True);weights/=np.maximum(count,1);coverage=np.log1p(count)/np.log(1009);base=weights@fields[t];row=weights@np.roll(fields[t].reshape(4,12,21,7),10,axis=2).reshape(1008,7);donor=weights@fields[donors[t]];cv.append(np.c_[base,coverage]);shift.append(np.c_[row,coverage]);shuffled.append(np.c_[donor,coverage])
 ids={s:np.array([i for i,e in enumerate(ROWS) if e['split']==s]) for s in ['train','val','test']};cv=torch.tensor(np.stack(cv),device='cuda',dtype=torch.float32);shift=torch.tensor(np.stack(shift),device='cuda',dtype=torch.float32);shuffled=torch.tensor(np.stack(shuffled),device='cuda',dtype=torch.float32);norm=cv[ids['train'],:,:7].square().mean((0,1)).sqrt().clamp_min(.001)
 for arr in [cv,shift,shuffled]:arr[:,:,:7]/=norm
 native=np.stack([np.isin(banks[e['token']]['sources'][keeps[e['token']]],['native','gtrs_native_top64']) for e in ROWS]);rank['source']=torch.tensor(native,device='cuda',dtype=torch.float32);quality=(rank['comp'][...,:4].prod(-1)==1)&(rank['source']<.5)
 for seed in [2,3,5]:
  for mode in ['none','spatial','temporal','flow','all','row_shifted_all','shuffled_all']:
   name=f'full_cv_rank_{mode}_s{seed}';path=G/'metrics'/f'{name}.json'
   if path.exists():continue
   if time.time()>deadline:return
   torch.manual_seed(seed);rng=np.random.default_rng(seed);model=CueHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);cue=(shift if mode=='row_shifted_all' else shuffled if mode=='shuffled_all' else cv).clone()
   channels={'none':[],'spatial':[1,2,6],'temporal':[0],'flow':[3,4]}.get(mode,list(range(7)));remove=[c for c in range(7) if c not in channels];cue[:,:,remove]=0;best=np.inf;last=0;state=None;history=[]
   def forward(take):return model(rank['features'][4][take],rank['tr'][take],rank['ego'][take],cue[take])
   for epoch in range(120):
    model.train();perm=rng.permutation(ids['train']);losses=[]
    for j in range(0,len(perm),8):
     take=torch.tensor(perm[j:j+8],device='cuda');opt.zero_grad(set_to_none=True);loss=loss_fn(forward(take),rank['y'][take],rank['comp'][take],'pair');loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
     take=torch.tensor(ids['val'],device='cuda');score=torch.cat([forward(z)[...,-1] for z in take.split(8)]);metrics=measure(score,rank['y'][take],rank['comp'][take],rank['source'][take]);v=float(metrics['regret'].mean());a=float(metrics['ooc'].nanmean())
    history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val_regret=v,val_ooc=a))
    if v<best-1e-5:best=v;state=copy.deepcopy(model.state_dict());last=epoch
    if epoch%20==0:print('CV_CUE_RANK',name,epoch,v,a,flush=True)
    if epoch-last>=30 or time.time()>deadline:break
   model.load_state_dict(state);model.eval()
   with torch.no_grad():
    score=torch.cat([forward(torch.arange(j,min(j+8,len(ROWS)),device='cuda'))[...,-1] for j in range(0,len(ROWS),8)]);metrics=measure(score,rank['y'],rank['comp'],rank['source']);s=score.cpu().numpy();y=rank['y'].cpu().numpy();q=quality.cpu().numpy();per=[dict(token=e['token'],log=e['log'],split=e['split'],quality_ooc=pair_accuracy(s[i][q[i]],y[i][q[i]]),**{k:float(v[i]) for k,v in metrics.items()}) for i,e in enumerate(ROWS)]
   dump(path,dict(name=name,mode=mode,seed=seed,phase='full',selected_epoch=last,history=history,per_scene=per,cues='history-only It,Ix,Iy,backward flow xy,photometric It,spatial magnitude; all modes keep same corridor coverage input'));torch.save(dict(state=state,mode=mode,normalization=norm.cpu()),G/'checkpoints'/f'{name}.pt');np.savez_compressed(G/'predictions'/f'{name}.npz',score=s);print('CV_CUE_RANK_DONE',name,flush=True)
 subprocess.run([sys.executable,'experiments/gradient_forecasting/gradient_cv_report.py'],cwd=P,check=True)
if __name__=='__main__':
 import subprocess
 run()
