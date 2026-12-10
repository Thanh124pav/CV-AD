"""Exercise final-confirmation inference on one OLD validation scene; no fresh labels."""
from common import *
from final_confirmation import select,infer_frozen,infer_rehead
from build_bank import load_model,image_input
from head_diagnosis import Head
@torch.inference_mode()
def run():
 torch.set_num_threads(2);chosen=select();e=next(e for e in ROWS if e['split']=='val');b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");keep=np.where(np.isfinite(o['oracle']))[0];model=load_model();vit=model.image_backbone.model.lora_vit;captured={};handles=[]
 for d in [3,6,9,12]:
  def hook(m,inp,out,d=d):captured[d]=out[:,:16].detach().clone()
  handles.append(vit.blocks[d-1].register_forward_hook(hook))
 comp={}
 def component(m,inp,out):comp.update({k:v[0].detach() for k,v in out[0].items()})
 handles.append(model.scorer.register_forward_hook(component));image,_,_=image_input(e);tr=torch.tensor(b['trajectories'],device='cuda')[None];et=model.hist_encoding(torch.tensor(b['ego'][-1],device='cuda')[None])[:,None];scene=model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1));model._score_trajectories(tr,scene,et);original=dict(scene=scene,components=comp.copy(),summary={});results=[];replay_errors={}
 for d in [3,6,9,12]:
  memory=model.image_backbone.neck(vit.norm(captured[d])).reshape(1,64,-1);x=model.pos_embed(tr.flatten(-2));features=[]
  for layer in model.scorer_attention.layers:x=layer(x,memory);features.append((x+et)[0].float())
  original['summary'][d]=features
 for entry in chosen:
  name=entry['name']+'_'+entry['selection'];c=entry['config']
  if name.startswith('rep_'):
   ckpt=torch.load(R/'checkpoints'/f'{name}.pt',map_location='cuda',weights_only=False);state=ckpt['state'];head=Head(128).cuda().eval();head.load_state_dict(state['head']);parameters=dict(model.named_parameters());saved={k:parameters[k].detach().clone() for k in state['adapted']}
   try:
    for k,v in state['adapted'].items():parameters[k].copy_(v)
    with torch.autocast('cuda',dtype=torch.bfloat16):
     memory=model.image_backbone(image.half().float().repeat(2,1,1,1,1),model.scene_embeds.repeat(2,1,1,1));adapted_et=model.hist_encoding(torch.tensor(b['ego'][-1],device='cuda')[None].repeat(2,1))[:,None];x=model.scorer_attention(model.pos_embed(tr.repeat(2,1,1,1).flatten(-2)),memory)+adapted_et;tt=torch.tensor(b['trajectories'][keep].reshape(-1,24)/np.tile([30,10,np.pi],8),device='cuda',dtype=torch.float32)[None];ee=torch.tensor(b['ego'][-1]/[10,10,np.pi,15,15,4,4,1,1,1,1],device='cuda',dtype=torch.float32)[None];s=head(x[:,keep],tt.repeat(2,1,1),ee.repeat(2,1))[0,:,-1].float().cpu().numpy()
   finally:
    for k,v in saved.items():parameters[k].copy_(v)
  elif name.startswith('rehead_'):s=infer_rehead(entry,b,keep,image,tr,et,model)
  else:s=infer_frozen(entry,b,keep,e['token'],OLD,original)
  assert s.shape==(len(keep),) and np.isfinite(s).all(),name
  if name.startswith(('rep_','rehead_')):
   saved=np.load(R/'metrics'/f'{name}_pred.npz')['score'][ROWS.index(e)];error=float(abs(saved-s).max());replay_errors[name]=error;assert np.allclose(saved,s,atol=.05,rtol=.01),(name,error);print('CONFIRMATION_REPLAY_ERROR',name,error,flush=True)
  results.append(name);print('SMOKE_CONFIRMATION_OK',name,flush=True)
 for h in handles:h.remove()
 dump(R/'metrics/confirmation_inference_smoke.json',dict(status='passed',old_val_token=e['token'],methods=results,replay_errors=replay_errors,scope='One old validation scene. Fresh labels never accessed. This checks inference schemas and checkpoint compatibility only.'))
if __name__=='__main__':run()
