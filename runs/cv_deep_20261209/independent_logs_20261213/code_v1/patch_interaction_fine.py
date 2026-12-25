"""9-level exhaustive pair interventions on ALL24 original development dense cases."""
from paper_cv_engine import *
from patch_interaction_bruteforce import metrics_gpu,save,bootstrap
from pathlib import Path
import hashlib,itertools,json,time
ROOT=R/'paper_visual_interactions_20261211';DEST=R/'patch_interaction_bruteforce_20261212/fine9';LEVELS=np.arange(-1.,1.001,.25)

@torch.inference_mode()
def main():
 DEST.mkdir(exist_ok=True,parents=True);(DEST/'scenes').mkdir(exist_ok=True);rows=[e for e in json.loads((ROOT/'data/manifest.json').read_text())['scenes'] if e['dense5'] and e['split']!='test'];assert len(rows)==24
 values={tuple(np.zeros(5))}
 for a,b in itertools.combinations(range(5),2):
  for x,y in itertools.product(LEVELS,repeat=2):
   v=np.zeros(5);v[a]=x;v[b]=y;values.add(tuple(v))
 profiles=np.array([tuple(np.zeros(5))]+sorted(values-{tuple(np.zeros(5))}),dtype='float32');assert len(profiles)==681
 manifest=DEST/'PROTOCOL.json'
 if not manifest.exists():dump(manifest,dict(scope='Exploratory fine-dose pair grid; ALL24 development dense cases chosen from original manifest, never officialtest. Original primary untouched.',scenes=[e['token'] for e in rows],levels=LEVELS.tolist(),profiles=681,selection='All24 original development full-factorial cases, no outcome-dependent selection.',reuse='Reuse previous measured profiles only when current baseline scores match exactly; record count. New inference for unseen quarter-level profiles.',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
 torch.set_num_threads(4);model=load_model().eval().requires_grad_(False)
 for e in rows:
  target=DEST/'scenes'/f"{e['token']}.npz"
  if target.exists():continue
  start=time.time();p=np.load(ROOT/'scenes'/e['token']/'profiles.npz');bank=np.load(ROOT/'banks'/f"{e['token']}.npz");eng=Engine(model,e,bank);regions=json.loads(str(p['top_regions']));oldprofiles=p['profiles'];oldscores=p['scores'];lookup={tuple(v):i for i,v in enumerate(oldprofiles)};reuse=np.array_equal(eng.clean,oldscores[0]);scores=[];reused=0
  for j,vis in enumerate(profiles):
   if reuse and tuple(vis) in lookup:s=oldscores[lookup[tuple(vis)]];reused+=1
   else:s,_=eng.edit(regions,vis.tolist())
   scores.append(s)
  scores=np.array(scores);gt=np.load(ROOT/'oracle'/e['split']/f"{e['token']}.npz");metrics=metrics_gpu(scores,gt['oracle'],gt['components'],bank['sources']);save(target,profiles=profiles,scores=scores,**metrics,reused_count=np.array(reused),seconds=np.array(time.time()-start),top_regions=p['top_regions']);eng.close();dump(DEST/'status.json',dict(completed=len(list((DEST/'scenes').glob('*.npz'))),total=24,token=e['token']));print('FINE9',e['split'],e['token'],'reused',reused,'new',len(profiles)-reused,round(time.time()-start,1),flush=True)
 dump(DEST/'DONE.json',dict(scenes=24,profiles_per_scene=681,total_profiles=24*681,scope='Exploratory development-only9-level pair sweeps. No new test claims.'))

if __name__=='__main__':main()
