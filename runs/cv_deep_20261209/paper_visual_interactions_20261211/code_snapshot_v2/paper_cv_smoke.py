"""Integration smoke on copied TRAIN-only cases, isolated from primary/test outputs."""
from common import *
OUT=R/'paper_visual_interactions_20261211'
import shutil,argparse

def prepare():
 smoke=OUT/'integration_smoke'
 if (smoke/'data/manifest.json').exists():return smoke
 m=json.loads((OUT/'data/manifest.json').read_text());ready=[e for e in m['scenes'] if e['split']=='train' and (OUT/'scenes'/e['token']/'DONE.json').exists() and (OUT/'oracle/train'/f"{e['token']}.npz").exists()];chosen=[]
 for e in ready:
  if e['log'] not in {x['log'] for x in chosen}:chosen.append(e)
  if len(chosen)==3:break
 assert len(chosen)==3;smoke=OUT/'integration_smoke';smoke.mkdir(exist_ok=True);(smoke/'data').mkdir(exist_ok=True);(smoke/'scenes').mkdir(exist_ok=True);(smoke/'banks').mkdir(exist_ok=True)
 rows=[]
 for e,role in zip(chosen,['train','val','test']):
  rows.append(dict(e,split=role,dense5=role=='test'));dest=smoke/'scenes'/e['token']
  if not dest.exists():dest.symlink_to(OUT/'scenes'/e['token'],target_is_directory=True)
  dest=smoke/'banks'/f"{e['token']}.npz"
  if not dest.exists():dest.symlink_to(OUT/'banks'/dest.name)
  (smoke/'oracle'/role).mkdir(exist_ok=True,parents=True);shutil.copy2(OUT/'oracle/train'/f"{e['token']}.npz",smoke/'oracle'/role/f"{e['token']}.npz")
 dump(smoke/'data/manifest.json',dict(scenes=rows,logs={r['log']:r['split'] for r in rows},purpose='Copied primaryTRAIN cases only; fake smoke roles do not involve official navtest.'))
 shutil.copy2(OUT/'PRECOMMIT.json',smoke/'PRECOMMIT.json');dump(smoke/'GPU_DONE.json',dict(smoke=True))
 if not (smoke/'metric_cache').exists():(smoke/'metric_cache').symlink_to(OUT/'metric_cache',target_is_directory=True)
 return smoke

def main(stage):
 smoke=prepare()
 if stage=='policy':
  import paper_cv_features,paper_cv_policy
  paper_cv_features.OUT=smoke;paper_cv_policy.OUT=smoke;paper_cv_policy.main();assert (smoke/'TEST_PREDICTIONS_DONE.json').exists();print('POLICY_INTEGRATION_SMOKE_PASSED',flush=True)
 elif stage=='cem':
  import paper_cv_downstream
  paper_cv_downstream.OUT=smoke;paper_cv_downstream.main();print('CEM_INTEGRATION_SMOKE_PASSED',flush=True)
 elif stage=='gtrs':
  import paper_cv_cross_scorer
  paper_cv_cross_scorer.OUT=smoke;paper_cv_cross_scorer.main();print('GTRS_INTEGRATION_SMOKE_PASSED',flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['policy','cem','gtrs']);main(p.parse_args().stage)
