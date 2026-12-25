"""Factorial head/representation diagnosis after joint training.
Freeze plain/matching LoRA checkpoints selected only on validation regret. Cache
actual scorer-decoder features, swap heads, then refit identical fixed readouts.
No fresh labels. Shared input/candidate context and old train/val/test partition.
"""
from common import *
import head_diagnosis as hd
from build_bank import load_model,image_input
from report import estimate
import collections
original_load=hd.load;feature_cache={};data_cache=None

def load(adapter_name):
 global data_cache
 if data_cache is None:
  with torch.inference_mode(False):data_cache=original_load('drivor')
 d={k:v for k,v in data_cache.items() if k!='features'};z=np.load(R/'adapted_decoder_cache'/f'{adapter_name}.npz');assert np.array_equal(z['tokens'],[e['token'] for e in ROWS]);
 with torch.inference_mode(False):d['features']={4:torch.tensor(z['features'],device='cuda',dtype=torch.float32)}
 return d

@torch.inference_mode()
def build_cache(name,model):
 target=R/'adapted_decoder_cache'/f'{name}.npz'
 if target.exists():return
 ckpt=torch.load(R/'checkpoints'/f'{name}_regret.pt',map_location='cuda',weights_only=False);state=ckpt['state'];params=dict(model.named_parameters());original={k:params[k].detach().clone() for k in state['adapted']};head=hd.Head(128).cuda().eval();head.load_state_dict(state['head']);features=[];replay=[]
 try:
  for k,v in state['adapted'].items():params[k].copy_(v)
  for start in range(0,len(ROWS),2):
   entries=ROWS[start:start+2];images=[];trajectories=[];egos=[];keeps=[];trs=[];normalized_egos=[]
   for e in entries:
    image,_,_=image_input(e);b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.where(np.isfinite(o['oracle']))[0];images.append(image.half().float());trajectories.append(b['trajectories']);egos.append(b['ego'][-1]);keeps.append(torch.tensor(keep,device='cuda'));trs.append(b['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8));normalized_egos.append(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1])
   with torch.autocast('cuda',dtype=torch.bfloat16):
    tr=torch.tensor(np.stack(trajectories),device='cuda');ego=torch.tensor(np.stack(egos),device='cuda');scene=model.image_backbone(torch.cat(images),model.scene_embeds.repeat(len(entries),1,1,1));x=model.scorer_attention(model.pos_embed(tr.flatten(-2)),scene)+model.hist_encoding(ego)[:,None];x=torch.stack([v[k] for v,k in zip(x,keeps)]);scores=head(x,torch.tensor(np.stack(trs),device='cuda',dtype=torch.float32),torch.tensor(np.stack(normalized_egos),device='cuda',dtype=torch.float32))[...,-1].float()
   features.append(x.float().cpu().numpy());replay.append(scores.cpu().numpy())
   if start%40==0:print('ADAPTED_DECODER_CACHE',name,start+len(entries),flush=True)
  features=np.concatenate(features);replay=np.concatenate(replay);saved=np.load(R/'metrics'/f'{name}_regret_pred.npz')['score'];error=abs(replay-saved);assert np.allclose(replay,saved,atol=.05,rtol=.01),('Replay mismatch',name,float(error.max()))
  target.parent.mkdir(exist_ok=True);partial=target.with_suffix('.partial')
  with partial.open('wb') as f:np.savez_compressed(f,features=features,tokens=np.array([e['token'] for e in ROWS]),replay=replay)
  partial.replace(target);dump(target.with_suffix('.json'),dict(adapter=name,selection='regret',max_replay_error=float(error.max()),mean_replay_error=float(error.mean()),dtype='float32 cache, decoder inference bfloat16 autocast, same two-scene batches as source evaluation',scope='Replay checks source checkpoint/cache compatibility; refit heads run float32 for every representation.'))
 finally:
  for k,v in original.items():params[k].copy_(v)
 print('ADAPTED_DECODER_CACHE_READY',name,flush=True)

@torch.inference_mode()
def swap_heads(adapter_seed):
 names=[f'rep_lora_pair_s{adapter_seed}',f'rep_lora_matching_pair_s{adapter_seed}'];target=R/'metrics'/f'head_swap_s{adapter_seed}.json'
 if target.exists() or not all((R/'adapted_decoder_cache'/f'{name}.npz').exists() for name in names):return
 data=load(names[0]);tr=data['tr'];ego=data['ego'];records=[]
 for feature_name in names:
  x=load(feature_name)['features'][4]
  for head_name in names:
   head=hd.Head(128).cuda().eval();ckpt=torch.load(R/'checkpoints'/f'{head_name}_regret.pt',map_location='cuda',weights_only=False);head.load_state_dict(ckpt['state']['head']);pred=[]
   for start in range(0,len(ROWS),8):pred.append(head(x[start:start+8],tr[start:start+8],ego[start:start+8])[...,-1])
   s=torch.cat(pred);m=hd.measure(s,data['y'],data['comp'],data['source'])
   for i,e in enumerate(ROWS):records.append(dict(token=e['token'],log=e['log'],split=e['split'],feature=feature_name,head=head_name,**{k:float(v[i]) for k,v in m.items()}))
 dump(target,dict(adapter_seed=adapter_seed,records=records,scope='2x2 checkpoint feature/head swap; all float32 head inference, same canonical labels and candidate context. Cross-model distribution shift/co-adaptation limits causal interpretation. Diagonal float32 replay is a precision control.'))
 print('HEAD_SWAP_COMPLETE',adapter_seed,flush=True)

def run():
 torch.set_num_threads(2);hd.load=load;model=None;deadline=float(os.environ['CV_DEADLINE'])-900
 while time.time()<deadline:
  pending=[]
  for seed in [2,3,5]:
   for mode in ['lora','lora_matching']:
    name=f'rep_{mode}_pair_s{seed}'
    if (R/'metrics'/f'{name}.json').exists():pending.append((name,seed,mode))
  work=[]
  for name,seed,mode in pending:
   if not (R/'adapted_decoder_cache'/f'{name}.npz').exists():
    if model is None:model=load_model().eval()
    build_cache(name,model)
   for readout_seed in [2,3,5]:
    for objective in ['pair','hardtop']:
     c=dict(name=f'rehead_{mode}_adapter{seed}_{objective}_s{readout_seed}',model=name,depth=4,width=128,objective=objective,seed=readout_seed,adapter_seed=seed,adapter_mode=mode,epochs=160,patience=40)
     if not (R/'metrics'/f"{c['name']}.json").exists():work.append(c)
  for seed in [2,3,5]:swap_heads(seed)
  if work:
   dump(R/'configs/frozen_adapted_readout.json',work);hd.run(work)
  else:time.sleep(30)
 print('FROZEN_ADAPTED_READOUT_STOPPED',flush=True)
if __name__=='__main__':run()
