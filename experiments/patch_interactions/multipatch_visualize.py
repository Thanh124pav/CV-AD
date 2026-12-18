from multipatch_labels import *
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
 manifest=json.loads((ROOT/'data/manifest.json').read_text());chosen=[];seen=set()
 for k in [5,4,3]:
  best=None
  for e in manifest['scenes']:
   if e['split']!='train' or e['log'] in seen:continue
   z=np.load(OUT/'labels'/f"{e['token']}.npz");pure=np.load(OUT/'pure_order'/f"{e['token']}.npz")['pure_order_quality_effect'];take=(z['active_count']==k)&z['essential']&(z['targets'][:,0]>=.01)&(pure>=.005);ix=np.flatnonzero(take)
   if not len(ix):continue
   i=int(ix[np.argmax(z['targets'][ix,0])]);gain=float(z['targets'][i,0])
   if best is None or gain>best['gain']:best=dict(token=e['token'],log=e['log'],order=k,index=i,profile=z['profiles'][i].tolist(),gain=gain,vs_additive=float(z['targets'][i,1]),vs_pair=float(z['targets'][i,2]),necessity=float(z['necessity_margin'][i]),pure_order_effect=float(pure[i]),native=float(z['targets'][i,3]),regret=float(z['targets'][i,4]))
  if best:chosen.append(best);seen.add(best['log'])
 figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
 for ex in chosen:
  e=next(e for e in manifest['scenes'] if e['token']==ex['token']);lab=np.load(OUT/'labels'/f"{ex['token']}.npz");v=np.array(ex['profile']);lookup={tuple(x):i for i,x in enumerate(lab['profiles'])};on=np.flatnonzero(v);sub=[]
  for k in range(len(on)+1):
   for subset in itertools.combinations(on,k):
    x=np.zeros(5);x[list(subset)]=v[list(subset)];i=lookup[tuple(x)];sub.append(dict(mask=''.join('1' if j in subset else '0' for j in range(5)),order=k,gain=float(lab['targets'][i,0]),index=i))
  p=np.load(ROOT/'scenes'/ex['token']/'profiles.npz');regions=json.loads(str(p['top_regions']));cams=['CAM_F0','CAM_B0','CAM_L0','CAM_R0'];strip=Image.new('RGB',(2296,336));colors=['cyan','orange','lime','red','magenta']
  for camera,name in enumerate(cams):
   im=Image.open(P/'data/sensor_blobs'/e['images'][name]).convert('RGB').resize((574,336));d=ImageDraw.Draw(im)
   for j,r in enumerate(regions):
    if r['camera']!=camera:continue
    x,y=r['x']/2,r['y']/2;d.rectangle((x,y,x+28,y+28),outline=colors[j],width=2);d.text((x,y-12),f'F{j+1}',fill=colors[j])
   d.text((8,8),name,fill='yellow');strip.paste(im,(camera*574,0))
  fig,axes=plt.subplots(3,1,figsize=(17,9),gridspec_kw=dict(height_ratios=[1.3,.6,1.4]));axes[0].imshow(strip);axes[0].axis('off');axes[1].bar(range(5),v,color=colors);axes[1].axhline(0,color='black',lw=.8);axes[1].set(xticks=range(5),xticklabels=[f'F{j+1}' for j in range(5)],ylabel='Visibility',ylim=(-1.1,1.1));gains=100*np.array([x['gain'] for x in sub]);c=['seagreen' if x['order']==ex['order'] else 'steelblue' for x in sub];axes[2].bar(range(len(sub)),gains,color=c);axes[2].axhline(0,color='black',lw=.8);axes[2].set(xticks=range(len(sub)),xticklabels=[x['mask'] for x in sub],ylabel='Accuracy change (pp)',xlabel='Bitmask F1..F5:1 applies the above level;0 retains original');axes[2].tick_params(axis='x',rotation=60);axes[2].grid(axis='y',alpha=.2);fig.suptitle(f"{ex['order']}-patch train example {ex['token']} | allproper-subsets measured | full gain {100*ex['gain']:.2f}pp; advantage vs bestproper {100*ex['necessity']:.2f}pp");fig.tight_layout();fig.savefig(figdir/f"all_subsets_{ex['order']}patch.png",dpi=160);plt.close(fig);ex['subsets']=sub
 dump(OUT/'MULTIPATCH_EXAMPLES.json',dict(scope='Oracle-selected illustrative train examples, differentlogs. Every proper subset at the same fixed nonzero levels is measured. Not a deployablegain or proof that pure k-way score term is the only cause.',examples=chosen));print('MULTIPATCH_FIGURES_DONE',flush=True)

if __name__=='__main__':main()
