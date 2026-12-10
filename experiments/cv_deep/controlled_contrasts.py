"""Matched configuration comparisons; average repeated seeds within scene before CI.
No test-based configuration selection. Scene/log CIs condition on available seeds.
"""
from common import *
import collections

def normalized_config(c):
 d={k:v for k,v in c.items() if k not in ['name','seed']}
 if str(d.get('model','')).startswith('drivor_summary_'):
  d['backbone_depth']=int(d['model'].split('_')[-1]);d['model']='drivor_summary'
 return d

def calculate(models,estimate):
 specifications=[
 ('decoder depth', 'decoder', 'depth',1,4),
 ('fixed optimization budget','decoder','epochs',160,480),
 ('head capacity', 'decoder', 'width',128,512),
 ('head nonlinearity', 'decoder', 'width',0,128),
 ('ranking objective', 'decoder', 'objective','pair','hardtop'),
 ('summary backbone depth','summary','backbone_depth',3,12),
 ('summary decoder depth','summary','depth',1,4),
 ('summary capacity','summary','width',128,512),
 ('component trajectory input','control','model','components_only','components_trajectory'),
 ('components versus trajectory','control','model','trajectory_only','components_trajectory'),
 ('temporal evidence','temporal','mode','current','temporal'),
 ('motion evidence','temporal','mode','temporal','temporal_flow'),
 ('image versus zero','temporal','mode','zero','current'),
 ('decoder adaptation','representation','mode','head','decoder'),
 ('LoRA adaptation','representation','mode','head','lora'),
 ('semantic auxiliary','representation','mode','lora','lora_semantic'),
 ('matching auxiliary','representation','mode','lora','lora_matching'),
 ('joint CV auxiliary','representation','mode','lora','lora_both')]
 family=lambda name: ('decoder' if name.startswith('dec_') else 'representation' if name.startswith('rep_') else name.split('_')[0])
 results=[]
 for title,fam,axis,a,b in specifications:
  groups=collections.defaultdict(dict)
  for x in models:
   if family(x['name'])!=fam or x['selection']!='regret':continue
   c=normalized_config(x['config']);value=c.get(axis)
   if value not in [a,b]:continue
   c.pop(axis,None);key=json.dumps(c,sort_keys=True);groups[key].setdefault(x['config']['seed'],{})[value]=x
  for key,seeds in groups.items():
   paired={seed:pair for seed,pair in seeds.items() if a in pair and b in pair}
   if not paired:continue
   out=dict(contrast=title,axis=axis,reference=a,intervention=b,controls=json.loads(key),selection='regret',seeds=sorted(paired),n_seeds=len(paired),splits={})
   for split in ['train','val','test']:
    by_scene=collections.defaultdict(lambda:collections.defaultdict(list));logs={};seed_means={}
    for seed,pair in paired.items():
     rows=[]
     for value in [a,b]:
      v=json.loads((R/'metrics'/f"{pair[value]['name']}.json").read_text());rows.append({r['token']:r for r in v['selections']['regret'] if r['split']==split})
     per_seed=collections.defaultdict(list)
     for token in rows[0].keys()&rows[1].keys():
      logs[token]=rows[0][token]['log']
      for metric in ['ooc','native','regret','zero']:
       delta=rows[1][token][metric]-rows[0][token][metric]
       if np.isfinite(delta):by_scene[token][metric].append(delta);per_seed[metric].append(delta)
     seed_means[str(seed)]={k:float(np.mean(v)) for k,v in per_seed.items()}
    out['splits'][split]=dict(delta={k:estimate([np.mean(v[k]) for v in by_scene.values() if k in v],[logs[t] for t,v in by_scene.items() if k in v]) for k in ['ooc','native','regret','zero']},per_seed_mean=seed_means)
   results.append(out)
 dump(R/'metrics/controlled_contrasts.json',dict(comparisons=results,scope='All available matched configurations, no selection by test. Seeds averaged within scene; log CI only captures evaluation-log uncertainty, not training-seed uncertainty. Incomplete seed sets explicitly marked.'))
 return results
