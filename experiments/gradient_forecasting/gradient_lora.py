"""Causal representation intervention: matched LoRA ranking vs gradient auxiliary.
Warm identical ranking readout per seed; fixed 577 candidate context; no future inputs.
"""
from gradient_heads import *
from build_bank import load_model
from gradient_factorized import loss_factor,metrics as fact_metrics
from representation_training import preload,configure_checkpoint
import signal,subprocess
L=G/'lora';L.mkdir(exist_ok=True)

def resume_old():
 state=json.loads((R/'durable_state.json').read_text())['jobs']['representation_training']
 if state['status']=='running':
  try:os.kill(state['pid'],signal.SIGCONT)
  except ProcessLookupError:pass

@torch.no_grad()
def snapshot(model,head,names):return dict(head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},adapted={k:p.detach().cpu().clone() for k,p in model.named_parameters() if k in names})

def infer(model,head,images,items,ids,gt,need_aux=False):
 if len(ids)==1:ids=ids+ids;trim=1
 else:trim=len(ids)
 batch=[items[i] for i in ids];n=len(ids);tr=torch.stack([d['fulltr'] for d in batch]);raw_ego=torch.stack([d['raw_ego'] for d in batch]);keep=torch.stack([d['keep'] for d in batch]);gi=torch.tensor(ids,device='cuda')
 with torch.autocast('cuda',dtype=torch.bfloat16):
  memory=model.image_backbone(images[ids].float(),model.scene_embeds.repeat(n,1,1,1));et=model.hist_encoding(raw_ego)[:,None];q=model.scorer_attention(model.pos_embed(tr.flatten(-2)),memory)+et;q=q.gather(1,keep[:,:,None].expand(-1,-1,256));gq=None
  if need_aux:
   # Generate proposals from the actual CURRENT memory. Future GT is only a supplied plan query.
   with torch.no_grad():tokens=model.trajectory_decoder(et+model.init_feature.weight[None],memory.detach());native=model.traj_head[-1](tokens[-1]).reshape(n,-1,8,3)
   context=torch.cat([native.detach(),gt['rawtr'][gi,None]],1);gq=(model.scorer_attention(model.pos_embed(context.flatten(-2)),memory)+et)[:,-1]
 current=memory.float().reshape(n,4,16,256).mean(2);zeros=torch.zeros_like(current);rtr=torch.stack([d['tr'] for d in batch]);ego=torch.stack([d['ego'] for d in batch]);x=ablate(features(current[:,None].expand(-1,201,-1,-1),zeros[:,None].expand(-1,201,-1,-1),q.float(),rtr,ego),'current_summary');scores=head.ranking(x);forecast=None
 if need_aux:
  gx=ablate(features(current,zeros,gq.float(),gt['tr'][gi],ego),'current_summary');forecast=head.gradient(gx,gt['tr'][gi],gt['h'][gi])
 return scores[:trim],None if forecast is None else forecast[:trim]

def run():
 torch.set_num_threads(3);deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'));images,items=preload();base=get_data('verified');index={w['token']:i for i,w in enumerate(base['rows']) if w['offset']==0};sel=torch.tensor([index[e['token']] for e in ROWS],device='cuda');gt={k:base[k][sel] for k in ['tr','h','y','mask']};gt['rawtr']=gt['tr'].reshape(-1,8,3)*torch.tensor([30,10,np.pi],device='cuda');gt['scale']=base['scale'];train=[i for i,e in enumerate(ROWS) if e['split']=='train'];val=[i for i,e in enumerate(ROWS) if e['split']=='val'];y=torch.stack([d['y'] for d in items]);comp=torch.stack([d['comp'] for d in items]);source=torch.tensor(np.stack([np.isin(np.load(OLD/'candidate_bank'/f"{e['token']}.npz")['sources'][d['keep'].cpu().numpy()],['native','gtrs_native_top64']) for e,d in zip(ROWS,items)]),device='cuda',dtype=torch.float32);configs=[dict(name=f'lora_gradient_{mode}_s{seed}',mode=mode,seed=seed,steps=400,lr=1e-5,head_lr=.0003,aux_weight=.1) for mode in ['none','temporal','spatial','both','shuffled_temporal','factorized_temporal'] for seed in [2,3,5]];dump(L/'configs.json',configs)
 paused=False
 for c in configs:
  target=L/f"{c['name']}.json"
  if target.exists():continue
  if time.time()>deadline:break
  torch.manual_seed(c['seed']);rng=np.random.default_rng(c['seed']);aux_rng=np.random.default_rng(c['seed']+1000);model=load_model().eval();head=GradientHead().cuda();warm=torch.load(G/'checkpoints'/f"verified_joint_none_s{c['seed']}.pt",map_location='cuda',weights_only=False)['state'];head.load_state_dict(warm)
  # Identical auxiliary decoder initialization in every mode, including no-aux control.
  auxwarm=torch.load(G/'checkpoints'/f"verified_joint_both_s{c['seed']}.pt",map_location='cuda',weights_only=False)['state'];head.load_state_dict({k:v for k,v in auxwarm.items() if k.startswith(('cam.','forecast.'))},strict=False)
  for p in model.parameters():p.requires_grad_(False)
  vit=model.image_backbone.model.lora_vit
  for name,p in vit.named_parameters():
   if '.linear_a_' in name or '.linear_b_' in name:p.requires_grad_(True)
  configure_checkpoint(vit);trainable=[(n,p) for n,p in model.named_parameters() if p.requires_grad];names={n for n,p in trainable};assert names
  opt=torch.optim.AdamW([{'params':head.parameters(),'lr':c['head_lr']},{'params':[p for n,p in trainable],'lr':c['lr']}],weight_decay=.001);best=np.inf;state=None;beststep=-1;history=[];start=time.time()
  # Record identical warm-start performance before any representation update.
  with torch.no_grad():
   head.eval();initial=torch.cat([infer(model,head,images,items,val[j:j+2],gt)[0][...,-1] for j in range(0,len(val),2)]);vi=torch.tensor(val,device='cuda');im=measure(initial,y[vi],comp[vi],source[vi]);best=float(im['regret'].mean());state=snapshot(model,head,names);history.append(dict(step=-1,val_regret=best,val_ooc=float(im['ooc'].nanmean())));torch.save(dict(config=c,state=state,step=-1,feature_protocol='BF16 batch2, FP16 stored pixels, current-only native65 auxiliary query'),L/f"{c['name']}.pt")
  completed_steps=0
  for step in range(c['steps']):
   if time.time()>deadline:break
   ids=rng.choice(train,size=2,replace=False).tolist();head.train();opt.zero_grad(set_to_none=True);z,pred=infer(model,head,images,items,ids,gt,c['mode']!='none');ii=torch.tensor(ids,device='cuda');rankloss=loss_fn(z,y[ii],comp[ii],'pair');auxloss=rankloss*0
   if pred is not None:
    ti=ii
    if c['mode']=='shuffled_temporal':ti=torch.tensor([aux_rng.choice([j for j in train if ROWS[j]['log']!=ROWS[i]['log']]) for i in ids],device='cuda')
    if c['mode']=='factorized_temporal':auxloss=loss_factor(pred,gt['y'][ti,:,:,0]*gt['scale'][0,0,0,0,0,0],gt['mask'][ti,:,:,0])
    else:auxloss=regression(pred,gt['y'][ti],gt['mask'][ti],c['mode'])
   loss=rankloss+c['aux_weight']*auxloss;assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],5);opt.step();completed_steps=step+1
   if not paused:
    old=json.loads((R/'durable_state.json').read_text())['jobs']['representation_training']
    if old['status']=='running':
     try:os.kill(old['pid'],signal.SIGSTOP);dump(L/'priority_pause.json',dict(pid=old['pid'],paused_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),resume_by='12:55UTC',reason='Prioritize user-requested causal visual-gradient experiment over completed-core hyperparameter sweep'))
     except ProcessLookupError:pass
    paused=True
   if step%25==0:print('LORA_GRAD_STEP',c['name'],step,'rank',float(rankloss.detach()),'aux',float(auxloss.detach()),'sec',round(time.time()-start,1),flush=True)
   if step%50==0 or step==c['steps']-1:
    head.eval();vs=[]
    with torch.no_grad():
     for j in range(0,len(val),2):vs.append(infer(model,head,images,items,val[j:j+2],gt)[0][...,-1])
     scores=torch.cat(vs);vi=torch.tensor(val,device='cuda');m=measure(scores,y[vi],comp[vi],source[vi]);v=float(m['regret'].mean());a=float(m['ooc'].nanmean())
    history.append(dict(step=step,rank_loss=float(rankloss.detach()),aux_loss=float(auxloss.detach()),val_regret=v,val_ooc=a,seconds=time.time()-start));dump(L/f"{c['name']}_progress.json",dict(config=c,history=history))
    if v<best-1e-5:best=v;state=snapshot(model,head,names);beststep=step;torch.save(dict(config=c,state=state,step=step,feature_protocol='BF16 batch2, FP16 stored pixels, current-only native65 auxiliary query'),L/f"{c['name']}.pt")
    print('LORA_GRAD_VAL',c['name'],step,v,a,flush=True)
    if step-beststep>=200:break
  if state is None:continue
  head.load_state_dict(state['head']);parameters=dict(model.named_parameters())
  with torch.no_grad():
   for n,p in state['adapted'].items():parameters[n].copy_(p)
   head.eval();scores=[];forecast=[]
   for j in range(0,len(ROWS),2):
    z,pred=infer(model,head,images,items,list(range(j,min(j+2,len(ROWS)))),gt,c['mode']!='none');scores.append(z[...,-1]);
    if pred is not None:forecast.append(pred)
   scores=torch.cat(scores);m=measure(scores,y,comp,source);s=scores.cpu().numpy();quality=(comp[...,:4].prod(-1)==1)&(source<.5);q=quality.cpu().numpy();yy=y.cpu().numpy();result=dict(config=c,steps_run=completed_steps,budget_truncated=bool(completed_steps<c['steps'] and time.time()>deadline),history=history,selected_step=beststep,seconds=time.time()-start,trainable_parameters=sum(p.numel() for n,p in trainable),per_scene=[dict(token=e['token'],log=e['log'],split=e['split'],quality_ooc=pair_accuracy(s[i][q[i]],yy[i][q[i]]),**{k:float(v[i]) for k,v in m.items()}) for i,e in enumerate(ROWS)])
   if forecast:
    f=torch.cat(forecast);test=torch.tensor([i for i,e in enumerate(ROWS) if e['split']=='test'],device='cuda')
    if c['mode']=='factorized_temporal':result['forecast_test']=fact_metrics(f[test],gt['y'][test,:,:,0]*gt['scale'][0,0,0,0,0,0],gt['mask'][test,:,:,0],torch.zeros(1,8,4,12,21,device='cuda'))
    else:result['forecast_test']=forecast_metrics(f[test],base,sel[test])
  np.savez_compressed(L/f"{c['name']}_pred.npz",score=s);dump(target,result);print('LORA_GRAD_DONE',c['name'],flush=True);del model,head,opt;torch.cuda.empty_cache()
 subprocess.run([sys.executable,'experiments/gradient_forecasting/gradient_lora_report.py'],cwd=P,check=True)
if __name__=='__main__':
 try:run()
 finally:resume_old()
