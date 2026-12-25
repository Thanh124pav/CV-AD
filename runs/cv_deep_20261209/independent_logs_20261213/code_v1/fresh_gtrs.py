from common import *
# Separate process: GTRS and DrivoR have different navsim module namespaces.
from gtrs_real import load_model,compose,interpolate,images
import gtrs_real
FRESH=R/os.environ.get('CV_FRESH_NAME','fresh');FD=FRESH/'data';gtrs_real.D=FD
@torch.inference_mode()
def run():
 torch.set_num_threads(4);model=load_model();h=model._trajectory_head;vocab=h.vocab.detach()[None];rows=json.loads((FD/'manifest.json').read_text())['scenes'];folder=FRESH/'cross_bank';folder.mkdir(exist_ok=True)
 for n,e in enumerate(rows):
  token=e['token'];target=folder/f'{token}_gtrs.npz'
  if target.exists():continue
  b=np.load(FRESH/'native_bank'/f'{token}.npz');image=images(e);ego=torch.tensor(np.r_[b['ego'][-1,7:11],b['ego'][-1,3:7]],device='cuda')[None];memory=model.img_feat_blc_dict(image)['avg_feat']+model._keyval_embedding.weight[None];status=model._status_encoding(ego)[:,None];embedded=h.encoder(h.pos_embed(vocab.flatten(-2)));out=h.transformer(embedded,memory)+status;native_logits={k:head(out).squeeze(-1) for k,head in h.heads.items()};ns=compose(native_logits)[0];ids=ns.topk(64).indices;tr40=np.r_[interpolate(b['trajectories']),vocab[0,ids].cpu().numpy()];context=torch.cat([vocab,torch.tensor(tr40,device='cuda')[None]],1);encoded=h.encoder(h.pos_embed(context.flatten(-2)));features={};handles=[]
  for d,layer in enumerate(h.transformer.layers,1):
   def hook(m,inp,out,d=d):features[f'features_{d}']=(out[:,8192:]+status)[0].cpu().half().numpy()
   handles.append(layer.register_forward_hook(hook))
  out=h.transformer(encoded,memory)+status
  for handle in handles:handle.remove()
  logits={k:head(out).squeeze(-1) for k,head in h.heads.items()};scores=compose(logits)[0,8192:];np.savez_compressed(target,trajectories40=tr40,sources=np.r_[b['sources'],np.array(['gtrs_native_top64']*64)],gtrs_score=scores.cpu().numpy(),gtrs_native_ids=ids.cpu().numpy());np.savez_compressed(folder/f'{token}_gtrs_visual_depth.npz',**features);print('FRESH_GTRS',n+1,token,len(tr40),flush=True)
if __name__=='__main__':run()
