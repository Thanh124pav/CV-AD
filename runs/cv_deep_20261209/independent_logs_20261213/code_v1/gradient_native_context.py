"""Rebuild forecast query context using ONLY the anchor's own current memory.
Earlier augmented windows must never reuse proposals generated at a later anchor.
"""
from common import *
from build_bank import load_model
G=R/'intensity_gradient'
@torch.inference_mode()
def run():
 torch.set_num_threads(2);rows=json.loads((G/'cache_full.json').read_text())['rows'];folder=G/'cache_verified';folder.mkdir(exist_ok=True);model=load_model();assert not model._config.full_history_status
 for i,w in enumerate(rows):
  source=np.load(G/'cache_full'/f"{w['token']}.npz");out={k:source[k] for k in source.files};hist=np.load(R/'temporal/cache'/f"{w['anchor']}.npz")['memory'];scene=torch.tensor(hist[w['offset']+3],device='cuda',dtype=torch.float32)[None];ego=torch.from_numpy(out['ego'])[None].cuda();et=model.hist_encoding(ego)[:,None];tokens=model.trajectory_decoder(et+model.init_feature.weight[None],scene);native=model.traj_head[-1](tokens[-1]).reshape(1,-1,model.poses_num,model.state_size);gt=torch.from_numpy(out['trajectory'])[None,None].cuda();context=torch.cat([native,gt],1);out['query_feature']=(model.scorer_attention(model.pos_embed(context.flatten(-2)),scene)+et)[0,-1].cpu().numpy();out['native_context']=native[0].cpu().numpy();out['feature_protocol']=np.array('native65_current_memory_only');target=folder/f"{w['token']}.npz";tmp=target.with_suffix('.partial')
  with tmp.open('wb') as f:np.savez_compressed(f,**out)
  tmp.replace(target)
  if i%80==0:print('CURRENT_NATIVE_CONTEXT',i+1,len(rows),flush=True)
 meta=json.loads((G/'cache_full.json').read_text());meta.update(phase='verified',feature_protocol='native65_current_memory_only',context='Native64 re-generated from each actual current cached image memory + current ego; append supplied logged plan. No later-image generated proposals.');dump(G/'cache_verified.json',meta);print('VERIFIED_CONTEXT_DONE',len(rows),flush=True)
if __name__=='__main__':run()
