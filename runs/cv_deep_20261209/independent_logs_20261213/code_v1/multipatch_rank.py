"""Ranking-loss followup to MSE identity collapse. Exploratory, same original splits."""
from multipatch_cnn import *
DEST=OUT/'rank_followup';KINDS=['dose_mlp','additive_cnn','joint_cnn_mlp']

@torch.inference_mode()
def policy_score(model,rows,scale):
 values=[];native=[];regret=[];zero=[]
 for e in rows:
  p=predict(model,e,scale);allowed=e['ternary']&(p[:,0]>.001)&(p[:,3]>=-.01)&(p[:,4]<=.005)&(p[:,5]<=.005);index=int(np.argmax(np.where(allowed,p[:,0],-np.inf))) if allowed.any() else 0;y=e['raw'][index];values.append(y[0]);native.append(y[3]);regret.append(y[4]);zero.append(y[5])
 q=float(np.nanmean(values));safe=np.nanmean(native)>=-.01 and np.nanmean(regret)<=.005 and np.nanmean(zero)<=.005;return q if safe else -1.,dict(quality=q,native=float(np.nanmean(native)),regret=float(np.nanmean(regret)),zero=float(np.nanmean(zero)),passes=bool(safe))


def fit_rank(kind,seed,rows,scale):
 path=DEST/f'{kind}_{seed}.pt';meta=DEST/f'{kind}_{seed}.json'
 if meta.exists():return json.loads(meta.read_text())
 torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model(kind,len(rows[0]['ego'])).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001);train=[e for e in rows if e['split']=='train' and np.isfinite(e['raw'][0,0])];val=[e for e in rows if e['split']=='val'];best=-2;history=[]
 for epoch in range(1,41):
  model.train();order=rng.permutation(len(train))
  for st in range(0,len(order),4):
   entries=[train[i] for i in order[st:st+4]];indices=[];positive=[];negative=[];validrank=[]
   for e in entries:
    ix=np.array([rng.choice(e['by_order'][int(k)]) for k in rng.integers(1,6,32)]);good=np.flatnonzero(e['raw'][:,0]>=.005);bad=np.flatnonzero(e['raw'][:,0]<=-.005);validrank.append(bool(len(good) and len(bad)));positive.append(rng.choice(good,8) if len(good) else np.zeros(8,int));negative.append(rng.choice(bad,8) if len(bad) else np.zeros(8,int));indices.append(ix)
   vis=torch.stack([e['v'][ix] for e,ix in zip(entries,indices)]);y=torch.stack([e['y'][ix] for e,ix in zip(entries,indices)]);mask=torch.stack([e['mask'][ix] for e,ix in zip(entries,indices)]);enc=encoded(model,entries);pred=model(enc,vis);losses=F.smooth_l1_loss(pred,y/scale,reduction='none');headweight=torch.tensor([1.,.15,.15,.15,.15,.15],device='cuda');reg=(losses*mask*headweight).sum()/(mask*headweight).sum().clamp_min(1);pv=torch.stack([e['v'][ix] for e,ix in zip(entries,positive)]);nv=torch.stack([e['v'][ix] for e,ix in zip(entries,negative)]);pp=model(enc,pv)[...,0];nnv=model(enc,nv)[...,0];vr=torch.tensor(validrank,device='cuda');rank=F.softplus(-(pp-nnv)).mean(1);rank=(rank*vr).sum()/vr.sum().clamp_min(1);loss=reg+.5*rank;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  if epoch==1 or epoch%5==0:
   score,metrics=policy_score(model,val,scale);history.append(dict(epoch=epoch,selection_score=score,metrics=metrics));print('RANK_EPOCH',kind,seed,epoch,metrics,flush=True)
   if score>best:best=score;selected=epoch;torch.save(model.state_dict(),path)
 result=dict(kind=kind,seed=seed,epoch=selected,validation_score=best,history=history,sha256=hashlib.sha256(path.read_bytes()).hexdigest());dump(meta,result);return result


def main():
 DEST.mkdir(exist_ok=True,parents=True);dump(DEST/'PROTOCOL.json',dict(scope='Exploratory followup to documented MSE collapse; not independent test.',change='add within-scene positive-vs-negative ranking loss .5weight; qualityhead weighted more; validation policy quality+guard selects checkpoints',epochs=40,seeds=SEEDS,architectures=KINDS,predicted_guards='q>.001 native>=-.01 regret<=.005 invalid<=.005',input_same_as_original_cnn=True));torch.set_num_threads(4);rows,scale=data();hist=[]
 for kind in KINDS:
  for seed in SEEDS:hist.append(fit_rank(kind,seed,rows,scale))
 dump(DEST/'SELECTION_FROZEN.json',hist);reports={}
 for kind in KINDS:
  allpred=[]
  for seed in SEEDS:
   m=Model(kind,len(rows[0]['ego'])).cuda();m.load_state_dict(torch.load(DEST/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True));values=[predict(m,e,scale) for e in rows];allpred.append(values);del m
  ensemble=[np.mean([pred[i] for pred in allpred],axis=0) for i in range(len(rows))]
  # The original summarizer uses q>0,r<=0. Apply fixed decision offsets only
  # in a copy; raw regression label metrics are retained separately below.
  decision=[]
  for p in ensemble:
   p=p.copy();p[:,0]-=.001;p[:,4]-=.005;decision.append(p)
  report=summarize_predictions(rows,decision);raw=summarize_predictions(rows,ensemble);report['raw_label_metrics']=raw['per_order_label_metrics'];reports[kind]=report;dump(DEST/f'{kind}_results.json',report);print('RANK_RESULT',kind,json.dumps(report['summary']),flush=True)
 dump(DEST/'RESULTS.json',dict(scope='Exploratory ranking followup: all test numbers retrospective; original primary unchanged. q/r decision offsets implement fixed documented followupguards, labelmetrics use original raw predictions.',results={k:v['summary'] for k,v in reports.items()},order_label_metrics={k:v['raw_label_metrics'] for k,v in reports.items()}));dump(DEST/'DONE.json',dict(models=9,epochs=40,seeds=SEEDS));print('RANK_DONE',flush=True)

if __name__=='__main__':main()
