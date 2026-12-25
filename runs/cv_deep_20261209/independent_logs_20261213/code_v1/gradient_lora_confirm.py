"""Locked independent-log confirmation for current-input vision-gradient LoRA arms.
Precision: same FP16 stored pixels, BF16 backbone/decoder batch2, F32 readout.
"""
from gradient_lora import *
from build_bank import image_input
@torch.inference_mode()
def run():
 torch.set_num_threads(2);cutoff=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'));opening=calendar.timegm(time.strptime('2026-12-09 13:05:00','%Y-%m-%d %H:%M:%S'));ending=calendar.timegm(time.strptime('2026-12-09 13:23:00','%Y-%m-%d %H:%M:%S'));roots=[R/n for n in ['fresh','fresh_expanded'] if (R/n/'oracle_complete.json').exists()];entries=[(root,e) for root in roots for e in json.loads((root/'data/manifest.json').read_text())['scenes']];images=[];items=[]
 def item(bank,keep):
  return {k:torch.tensor(v,device='cuda',dtype=torch.long if k=='keep' else torch.float32) for k,v in dict(fulltr=bank['trajectories'],raw_ego=bank['ego'][-1],keep=keep,tr=bank['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),ego=bank['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1]).items()}
 # Only frozen candidate indices and current images here; no numerical oracle files opened.
 selections={str(root):json.loads((root/'labelled_indices.json').read_text()) for root in roots}
 for n,(root,e) in enumerate(entries):
  im,_,_=image_input(e);images.append(im[0].half());b=np.load(root/'candidate_bank'/f"{e['token']}.npz");items.append(item(b,np.array(selections[str(root)][e['token']],dtype=np.int64)))
  if n%25==0:print('LORA_CONFIRM_INPUTS',n+1,len(entries),flush=True)
 images=torch.stack(images);oldidx=[i for i,e in enumerate(ROWS) if e['split']=='val'][:2];oldimages=[];olditems=[]
 for i in oldidx:
  e=ROWS[i];im,_,_=image_input(e);oldimages.append(im[0].half());b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");keep=np.flatnonzero(np.isfinite(np.load(OLD/'metrics'/f"{e['token']}_oracle.npz")['oracle']));olditems.append(item(b,keep))
 oldimages=torch.stack(oldimages)
 while time.time()<cutoff:time.sleep(min(20,cutoff-time.time()))
 selected={};arms=['none','temporal','spatial','both','shuffled_temporal','factorized_temporal']
 for arm in arms:
  paths=[L/f'lora_gradient_{arm}_s{seed}.json' for seed in [2,3,5]]
  if not all(p.exists() for p in paths):continue
  if any(json.loads(p.read_text())['budget_truncated'] for p in paths):continue
  for seed in [2,3,5]:selected[f'{arm}_s{seed}']=L/f'lora_gradient_{arm}_s{seed}.pt'
 dump(L/'confirmation_selection.json',dict(models=list(selected),rule='Every prespecified complete3seed arm, nontruncated; old-validation regret state, includes initial warm-start option. No sealed selection.',selected_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 model=load_model().eval();parameters=dict(model.named_parameters());head=GradientHead().cuda().eval();audit={};failed=set()
 for name,path in selected.items():
  ck=torch.load(path,map_location='cuda',weights_only=False);head.load_state_dict(ck['state']['head'])
  for n,v in ck['state']['adapted'].items():parameters[n].copy_(v)
  predictions=[]
  for i in range(len(oldidx)):predictions.append(infer(model,head,oldimages,olditems,[i],None)[0][0,:,-1].cpu().numpy())
  expected=np.load(L/f'lora_gradient_{name}_pred.npz')['score'][oldidx];delta=float(np.max(abs(np.stack(predictions)-expected)));audit[name]=delta
  if delta>1e-3:failed.add(name.rsplit('_s',1)[0])
 dump(L/'confirmation_precision_audit.json',dict(max_errors=audit,excluded_arms=sorted(failed),tolerance=.001,protocol='FP16 stored pixels -> BF16 duplicate batch2 backbone/status/decoder -> float32 normalization/readout; compare saved old-val predictions before opening independent outcomes.'))
 selected={k:v for k,v in selected.items() if k.rsplit('_s',1)[0] not in failed}
 while time.time()<opening:time.sleep(min(20,opening-time.time()))
 # Numerical independent oracle labels are first opened after this clock gate.
 oracles=[]
 for root,e in entries:
  o=np.load(root/'oracle'/f"{e['token']}.npz");oracles.append({k:o[k] for k in o.files})
 records=[]
 for name,path in selected.items():
  if time.time()>ending:break
  ck=torch.load(path,map_location='cuda',weights_only=False);head.load_state_dict(ck['state']['head'])
  for n,v in ck['state']['adapted'].items():parameters[n].copy_(v)
  scores=[]
  for i,(root,e) in enumerate(entries):
   s=infer(model,head,images,items,[i],None)[0][0,:,-1].cpu().numpy();scores.append(s);o=oracles[i];keep=o['labelled_indices'];assert np.array_equal(keep,items[i]['keep'].cpu().numpy());b=np.load(root/'candidate_bank'/f"{e['token']}.npz");y=o['oracle'];valid=np.prod(o['components'][:,:4],axis=1)==1;new=~np.isin(b['sources'][keep],['native','gtrs_native_top64']);records.append(dict(token=e['token'],log=e['log'],method=name,ooc=pair_accuracy(s[new],y[new]),quality_ooc=pair_accuracy(s[new&valid],y[new&valid]),native_union=pair_accuracy(s[~new],y[~new]),regret=float(y.max()-y[s.argmax()]),zero=float(np.prod(o['components'][s.argmax(),:4])==0)))
  np.savez_compressed(L/f'confirmation_{name}.npz',score=np.stack(scores));dump(L/'CONFIRMATION_progress.json',dict(per_scene=records,completed_models=sorted({r['method'] for r in records})));print('LORA_CONFIRM_MODEL_DONE',name,len(entries),flush=True)
 summary={name:{m:float(np.nanmean([r[m] for r in records if r['method']==name])) for m in ['ooc','quality_ooc','native_union','regret','zero']} for name in sorted({r['method'] for r in records})};dump(L/'CONFIRMATION.json',dict(scenes=len(entries),logs=len({e['log'] for root,e in entries}),selected=list(selected),summary=summary,per_scene=records,scope='Independent logs, all fitting stopped12:55; labels first opened13:05. Current-only frozen LoRA checkpoints. Old-val precision checked. No result-driven fit.'));print('LORA_CONFIRM_DONE',len(summary),flush=True)
if __name__=='__main__':run()
