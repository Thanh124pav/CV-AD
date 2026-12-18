from patch_interaction_bruteforce import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

@torch.inference_mode()
def main():
 fine=OUT/'fine9';assert (fine/'DONE.json').exists();dest=fine/'analysis';dest.mkdir(exist_ok=True);rows=[e for e in json.loads((ROOT/'data/manifest.json').read_text())['scenes'] if e['dense5'] and e['split']!='test'];records=[];pairs=[];examples=[]
 for e in rows:
  token=e['token'];z=np.load(fine/'scenes'/f'{token}.npz');v=z['profiles'];q=z['quality'];q0=q[0];s=z['scores'];lookup={tuple(x):i for i,x in enumerate(v)};active=np.count_nonzero(v,axis=1);guard=(z['regret']<=z['regret'][0]+1e-8)&(z['zero']<=z['zero'][0]);guard &= z['native']>=z['native'][0]-.01 if np.isfinite(z['native'][0]) else True;coarse=np.isin(v,[-1.,-.5,0.,.5,1.]).all(1);g=np.load(ROOT/'oracle'/e['split']/f'{token}.npz');b=np.load(ROOT/'banks'/f'{token}.npz');additive=np.broadcast_to(s[0],s.shape).copy()
  for f in range(5):
   for level in np.unique(v[:,f]):
    if level==0:continue
    single=np.zeros(5);single[f]=level;additive[v[:,f]==level]+=s[lookup[tuple(single)]]-s[0]
  null=metrics_gpu(additive,g['oracle'],g['components'],b['sources']);save(dest/f'{token}_additive.npz',**null)
  if np.isfinite(q0):
   best=choose(q,guard,v);old=choose(q,guard&coarse,v);single=choose(q,guard&(active<=1),v);records.append(dict(token=token,log=e['log'],split=e['split'],fine_gain=float(q[best]-q0),coarse_gain=float(q[old]-q0),fine_minus_coarse=float(q[best]-q[old]),single_gain=float(q[single]-q0),profile=v[best].tolist(),quarter_level_strictly_needed=bool(q[best]>q[old]+1e-6)))
  for a,bindex in itertools.combinations(range(5),2):
   mask=(v[:,[f for f in range(5) if f not in [a,bindex]]]==0).all(1)
   if not np.isfinite(q0):continue
   ibest=choose(q,guard&mask,v);iold=choose(q,guard&mask&coarse,v);pair=dict(token=token,log=e['log'],split=e['split'],a=a,b=bindex,best_index=ibest,fine_gain=float(q[ibest]-q0),fine_minus_coarse=float(q[ibest]-q[iold]));pairs.append(pair)
   for ix in np.flatnonzero(mask&(active==2)&guard):
    sa=np.zeros(5);sa[a]=v[ix,a];sb=np.zeros(5);sb[bindex]=v[ix,bindex];qa=q[lookup[tuple(sa)]];qb=q[lookup[tuple(sb)]];rescue=qa<=q0+1e-6 and qb<=q0+1e-6 and q[ix]>=q0+.01;pure=rescue and q[ix]>=null['quality'][ix]+.005
    if e['split']=='train':examples.append(dict(**pair,profile_index=int(ix),gain=float(q[ix]-q0),single_a_gain=float(qa-q0),single_b_gain=float(qb-q0),nonadditive_gain=float(q[ix]-null['quality'][ix]),rescue=bool(rescue),nonadditive_rescue=bool(pure)))
  print('FINE_ANALYSIS',e['split'],token,flush=True)
 groups={}
 for split in ['train','val']:
  rs=[x for x in records if x['split']==split];groups[split]=dict(eligible=len(rs),quarter_level_strict_improvement_scenes=sum(x['quarter_level_strictly_needed'] for x in rs),**{k:bootstrap([x[k] for x in rs],[x['log'] for x in rs]) for k in ['fine_gain','coarse_gain','fine_minus_coarse','single_gain']})
 picked=[];logs=set()
 for ex in sorted(examples,key=lambda x:(x['nonadditive_rescue'],x['rescue'],x['nonadditive_gain'],x['gain']),reverse=True):
  if ex['log'] in logs:continue
  picked.append(ex);logs.add(ex['log'])
  if len(picked)==3:break
 for number,ex in enumerate(picked):
  e=next(e for e in rows if e['token']==ex['token']);z=np.load(fine/'scenes'/f"{ex['token']}.npz");null=np.load(dest/f"{ex['token']}_additive.npz");q=z['quality'];v=z['profiles'];lookup={tuple(x):i for i,x in enumerate(v)};a,b=ex['a'],ex['b'];levels=np.arange(-1,1.001,.25);grids=[]
  for variable in [q-q[0],null['quality']-null['quality'][0],q-null['quality']]:
   grid=np.zeros((9,9))
   for i,y in enumerate(levels):
    for j,x in enumerate(levels):
     vis=np.zeros(5);vis[a]=x;vis[b]=y;grid[i,j]=100*variable[lookup[tuple(vis)]]
   grids.append(grid)
  fig,axes=plt.subplots(1,4,figsize=(20,4));regions=json.loads(str(z['top_regions']));ra,rb=regions[a],regions[b];cam=ra['camera'];names=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];rgb=np.array(Image.open(P/'data/sensor_blobs'/e['images'][names[cam]]).convert('RGB').resize((1148,672)));axes[0].imshow(rgb)
  for r,label,color in [(ra,f'F{a+1}','cyan'),(rb,f'F{b+1}','lime')]:
   if r['camera']==cam:axes[0].add_patch(Rectangle((r['x'],r['y']),56,56,fill=False,color=color,lw=2));axes[0].text(r['x'],r['y'],label,color=color)
  axes[0].axis('off');axes[0].set_title(f'Train example: {names[cam]}');limit=max(float(abs(np.array(grids)).max()),.1)
  for ax,grid,title in zip(axes[1:],grids,['Actual accuracy delta (pp)','Additive-score null delta (pp)','Actual minus additive (pp)']):
   im=ax.imshow(grid,origin='lower',extent=[-1.125,1.125,-1.125,1.125],cmap='RdBu_r',vmin=-limit,vmax=limit);ax.set(title=title,xlabel=f'F{a+1}: blur < 0 < sharpen',ylabel=f'F{b+1}: blur < 0 < sharpen',xticks=levels[::2],yticks=levels[::2]);ax.plot(0,0,'ko',ms=4);ax.plot(v[ex['profile_index'],a],v[ex['profile_index'],b],'s',mfc='none',mec='lime',ms=10,mew=2)
  fig.colorbar(im,ax=axes[1:].tolist(),fraction=.025,pad=.02);fig.suptitle(f"{ex['token']} | illustrative oracle-selected training example; other3patches original");fig.savefig(dest/f'pair_landscape_{number+1}.png',dpi=160,bbox_inches='tight');plt.close(fig)
 dump(fine/'RESULTS.json',dict(scope='Exploratory development only. Same24logs, same681pairprofiles at9levels; all181coarse5levelprofiles reused after exactbaselineparity,500newprofiles/case. Oracle comparisons are search-resolution ceilings, not deployable gain. No GT-based test reselection.',groups=groups,per_scene=records,pairwise=pairs,illustrative_training_examples=picked));print(json.dumps(groups,indent=2));print('FINE_ANALYSIS_DONE',flush=True)

if __name__=='__main__':main()
