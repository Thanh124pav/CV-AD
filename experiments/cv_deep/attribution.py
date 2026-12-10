"""Pair-specific Integrated Gradients + deletion faithfulness on original frozen scorer.
All-577 fixed context; retrospective pair selection is diagnostic only.
Clean labels do NOT label edited scenes as physical counterfactuals.
"""
from common import *
from build_bank import load_model,image_input
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
@torch.no_grad()
def score(model,image,tr,et):return model._score_trajectories(tr,model.image_backbone(image,model.scene_embeds.repeat(1,1,1,1)),et)[0]
def run():
 torch.set_num_threads(4);model=load_model();folder=R/'attribution';folder.mkdir(exist_ok=True);deadline=float(os.environ['CV_DEADLINE'])
 # Validation/test first so sufficient held-out exploratory coverage survives deadline.
 rows=sorted(ROWS,key=lambda e:({'val':0,'test':1,'train':2}[e['split']],e['log'],e['index']))
 # Held-out coverage is complete; retain a fixed 13-scene train comparison and
 # prioritize the remaining GPU budget for representation/readout ablations.
 train_rows=[e for e in rows if e['split']=='train'][:13];rows=[e for e in rows if e['split']!='train']+train_rows
 for n,e in enumerate(rows):
  target=folder/f"{e['token']}.npz"
  if target.exists():
   with np.load(target) as previous:
    if not previous['eligible'] or 'wrong_steps' in previous.files:continue
   target.rename(target.with_suffix('.legacy16.npz'))
  if time.time()>deadline:break
  b=np.load(OLD/'candidate_bank'/f"{e['token']}.npz");o=np.load(OLD/'metrics'/f"{e['token']}_oracle.npz");ids=np.where(np.isfinite(o['oracle']))[0];y=o['oracle'][ids];s=b['baseline'][ids];src=b['sources'][ids];i,j=np.triu_indices(len(ids),1);dy=y[i]-y[j];valid=(src[i]!='native')&(src[j]!='native')&(abs(dy)>.02);wrong=valid&((s[i]-s[j])*dy<0);correct=valid&((s[i]-s[j])*dy>0)
  if not wrong.any():np.savez_compressed(target,eligible=False);continue
  error=int(np.argmax(np.where(wrong,abs(dy),-1)));native=b['native_distance'][ids];cov=np.stack([abs(dy),(native[i]+native[j])/2],-1);candidates=np.where(correct)[0];pairs=[('wrong',error)]
  if len(candidates):
   difference=(cov[candidates]-cov[error])/[.1,1.];matched=int(candidates[np.argmin((difference**2).sum(-1))]);pairs.append(('correct_margin_novelty_matched',matched))
  image,_,_=image_input(e);image=image.detach();tr=torch.tensor(b['trajectories'],device='cuda')[None];et=model.hist_encoding(torch.tensor(b['ego'][-1],device='cuda')[None])[:,None].detach();base=F.interpolate(F.interpolate(image[0],(42,72),mode='bilinear',align_corners=False),(672,1148),mode='bilinear',align_corners=False)[None].detach();delta=image-base;out=dict(eligible=True,pair_covariates=cov[[p for label,p in pairs]],pair_ids=np.array([[ids[i[p]],ids[j[p]]] for label,p in pairs]),pair_labels=np.array([label for label,p in pairs]),oracle_pair_margin=dy[[p for label,p in pairs]])
  clean=score(model,image,tr,et);baseline=score(model,base,tr,et)
  for label,pair in pairs:
   a,c=ids[i[pair]],ids[j[pair]];direction=float(np.sign(dy[pair]));gradient=torch.zeros_like(image);steps=16
   for k,alpha in enumerate(np.linspace(0,1,steps+1)):
    x=(base+float(alpha)*delta).detach().requires_grad_(True);scene=model.image_backbone(x,model.scene_embeds.repeat(1,1,1,1));scores=model._score_trajectories(tr,scene,et)[0];margin=(scores[a]-scores[c])*direction;g=torch.autograd.grad(margin,x)[0];gradient+=g.detach()*(.5 if k in [0,steps] else 1)
   expected=float(((clean[a]-clean[c])-(baseline[a]-baseline[c]))*direction)
   while steps<256:
    attr=delta*gradient/steps
    if abs(float(attr.sum())-expected)<=.05+.1*abs(expected):break
    newsteps=steps*2
    for k in range(1,newsteps,2):
     x=(base+(k/newsteps)*delta).detach().requires_grad_(True);scene=model.image_backbone(x,model.scene_embeds.repeat(1,1,1,1));scores=model._score_trajectories(tr,scene,et)[0];margin=(scores[a]-scores[c])*direction;gradient+=torch.autograd.grad(margin,x)[0].detach()
    steps=newsteps
   attr=delta*gradient/steps;out[label+'_steps']=steps;out[label+'_valid_completeness']=abs(float(attr.sum())-expected)<=.05+.1*abs(expected)
   grid=F.adaptive_avg_pool2d(attr.abs().sum(2)[0,:,None],(12,21))[:,0];signed=F.adaptive_avg_pool2d(attr.sum(2)[0,:,None],(12,21))[:,0];out[label+'_attribution']=grid.cpu().numpy();out[label+'_signed']=signed.cpu().numpy();expected=float(((clean[a]-clean[c])-(baseline[a]-baseline[c]))*direction);out[label+'_completeness']=np.array([float(attr.sum()),expected,float(abs(attr.sum()-expected)/(abs(expected)+1e-5))]);top=torch.zeros_like(grid);budget=max(1,int(top.numel()*.1));top.flatten()[grid.flatten().topk(budget).indices]=1;random=top.clone();rng=np.random.default_rng(123+n)
   for cam in range(4):
    for row in range(12):random[cam,row]=top[cam,row,torch.tensor(rng.permutation(21),device='cuda')]
   margins=[float((clean[a]-clean[c])*direction)]
   for mask in [top,random]:
    m=F.interpolate(mask[:,None],(672,1148),mode='nearest')[None];sc=score(model,image*(1-m)+base*m,tr,et);margins.append(float((sc[a]-sc[c])*direction))
   out[label+'_deletion_margins']=np.array(margins);out[label+'_top_mask']=top.cpu().numpy()
  np.savez_compressed(target,**out);status('pair_integrated_gradients',scene=n,total=len(rows));print('PAIR_IG',n+1,e['token'],[(label,out[label+'_completeness'].tolist(),out[label+'_deletion_margins'].tolist()) for label,p in pairs],flush=True)
  if n<6:
   rgb=(image[0]*image.new_tensor([.229,.224,.225])[:,None,None]+image.new_tensor([.485,.456,.406])[:,None,None]).clamp(0,1).permute(0,2,3,1).cpu().numpy();fig,axs=plt.subplots(len(pairs),4,figsize=(16,3*len(pairs)),squeeze=False)
   for row,(label,p) in enumerate(pairs):
    heat=out[label+'_attribution'];heat=heat/(np.percentile(heat,98)+1e-8)
    for cam in range(4):axs[row,cam].imshow(rgb[cam]);axs[row,cam].imshow(heat[cam],extent=(0,1148,672,0),cmap='magma',alpha=.45,vmin=0,vmax=1);axs[row,cam].axis('off');axs[row,cam].set_title(label)
   fig.suptitle(e['token']+' | pair-specific Integrated Gradients (blur baseline)');fig.tight_layout();fig.savefig(R/'figures'/f'pair_ig_{n}.png',dpi=120);plt.close(fig)
 dump(R/'attribution_complete.json',dict(scope='All 29 val + 39 old test scenes, first 13 sorted train scenes; valid-completeness filtering remains mandatory',planned_scenes=len(rows),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
if __name__=='__main__':run()
