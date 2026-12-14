"""Fresh recording-session disjoint expansion:200train50val50test logs."""
from paper_cv_prepare import *
import paper_cv_prepare as original
OUT=R/'independent_logs_20261213';TARGETS={'train':200,'val':50,'test':50}
def session(log):return log.rsplit('_',2)[0]

def reserve_new():
 OUT.mkdir(exist_ok=True);(OUT/'data').mkdir(exist_ok=True);manifest=OUT/'data/manifest.json'
 if manifest.exists():return json.loads(manifest.read_text())
 cfg=Path('/home/thanhpv/autonomous driving/navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter');configs={g:OmegaConf.load(cfg/(name+'.yaml')) for g,name in [('development','navtrain'),('official_test','navtest')]};allowed={g:set(v.tokens) for g,v in configs.items()};logsets={g:set(v.log_names) for g,v in configs.items()};exclude=OUT/'data/EXCLUSIONS.json'
 if not exclude.exists():
  logs={x.stem for x in (P/'data/logs').glob('*.pkl')}
  for path in (P/'runs').rglob('*manifest*.json'):
   try:
    obj=json.loads(path.read_text());logs.update(x['log'] for x in obj.get('scenes',[]) if isinstance(x,dict) and 'log'in x)
    if isinstance(obj.get('logs'),dict):logs.update(obj['logs'])
   except (ValueError,OSError,TypeError):pass
  dump(exclude,dict(logs=sorted(logs),sessions=sorted(set(map(session,logs))),rule='Exclude all previous logs AND all chunks from any previously used recording session.'))
 exclusions=json.loads(exclude.read_text());old_sessions=set(exclusions['sessions']);eligible={log for group,logs in logsets.items() for log in logs if session(log) not in old_sessions};cache=OUT/'data/metadata';cache.mkdir(exist_ok=True);state=OUT/'data/POOL.json';pool=json.loads(state.read_text())['pool'] if state.exists() else [];seen={x['log'] for x in pool}
 def add(log,path):
  if log not in eligible or log in seen:return
  group='official_test' if log in logsets['official_test'] else 'development';frames=load_numeric_metadata(path);ix=[i for i in range(3,len(frames)-10) if frames[i]['token'] in allowed[group] and frames[i]['roadblock_ids']]
  if len(ix)<3:return
  x=np.array([[np.linalg.norm(frames[i]['ego_dynamic_state'][:2])/15,len(frames[i]['anns']['gt_names'])/40,i/max(len(frames)-1,1)] for i in ix]);selected=[int(np.argmin(abs(x[:,2]-.5)))]
  while len(selected)<3:
   valid=[j for j,i in enumerate(ix) if all(abs(i-ix[k])>=16 for k in selected)]
   if not valid:return
   selected.append(max(valid,key=lambda j:min(float(np.linalg.norm(x[j]-x[k])) for k in selected)))
  choices=[]
  for j in sorted(selected):
   i=ix[j];f=frames[i];choices.append(dict(token=f['token'],log=log,session=session(log),index=i,images={c:f['cams'][c]['data_path'] for c in CAMS},map_location=f['map_location'],speed=float(np.linalg.norm(f['ego_dynamic_state'][:2])),actor_count=len(f['anns']['gt_names']),driving_command=np.asarray(f['driving_command']).tolist(),source_group=group))
  dest=cache/(log+'.pkl')
  if not dest.exists():dest.write_bytes(path.read_bytes())
  pool.append(dict(log=log,session=session(log),location=choices[0]['map_location'],group=group,scenes=choices));seen.add(log);dump(state,dict(pool=pool,available_logs=len(eligible)));print('NEW_POOL',len(pool),len({x['session'] for x in pool}),group,log,flush=True)
 oldmeta=R/'paper_visual_interactions_20261211/data/metadata'
 for path in sorted(oldmeta.glob('*.pkl')):
  if path.stem in eligible:add(path.stem,path)
 for name in ['trainval','test']:
  marker=OUT/'data'/f'METADATA_{name.upper()}_DONE.json'
  if marker.exists():continue
  url=f'https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/{REV}/openscene-v1.1/openscene_metadata_{name}.tgz'
  with requests.get(url,stream=True,timeout=(40,180)) as response:
   response.raise_for_status()
   with tarfile.open(fileobj=response.raw,mode='r|gz') as archive:
    for member in archive:
     if not member.isfile() or not member.name.endswith('.pkl'):continue
     log=Path(member.name).stem
     if log not in eligible or log in seen:continue
     path=cache/(log+'.pkl');path.write_bytes(archive.extractfile(member).read());add(log,path)
  dump(marker,dict(complete=True))
 groups={}
 for row in pool:groups.setdefault(row['session'],[]).append(row)
 official={s for s,rs in groups.items() if any(x['group']=='official_test' for x in rs)};dev={s for s in groups if s not in official}
 def key(s):return hashlib.sha256(('independent20261213'+s).encode()).hexdigest()
 def round_sessions(ss):
  cities={}
  for s in ss:cities.setdefault(groups[s][0]['location'],[]).append(s)
  for city in cities:cities[city].sort(key=key)
  result=[]
  while any(cities.values()):
   for city in sorted(cities):
    if cities[city]:result.append(cities[city].pop(0))
  return result
 ordered=round_sessions(dev);test_sessions=sorted(official,key=key);taken=[]
 # Official fresh sessions alone have too few logs; add fixed new navtrain
 # sessions. Explicitly a session-heldout confirmation, not pure officialnavtest.
 while len(taken)<10 or sum(len(groups[s]) for s in test_sessions)<50:
  if not ordered:raise RuntimeError('Insufficient fresh sessions for50testlogs')
  s=ordered.pop(0);taken.append(s);test_sessions.append(s)
 val_sessions=[]
 while len(val_sessions)<20 or sum(len(groups[s]) for s in val_sessions)<50:
  if not ordered:raise RuntimeError('Insufficient validation sessions')
  val_sessions.append(ordered.pop(0))
 train_sessions=ordered;assignments={'train':train_sessions,'val':val_sessions,'test':test_sessions}
 def select(ss,n):
  candidates={s:sorted(groups[s],key=lambda row:hashlib.sha256(('newlog'+row['log']).encode()).hexdigest()) for s in ss};result=[]
  while len(result)<n and any(candidates.values()):
   for s in sorted(candidates,key=key):
    if candidates[s]:result.append(candidates[s].pop(0))
    if len(result)==n:break
  if len(result)!=n:raise RuntimeError(f'Insufficient fresh logs:{len(result)}/{n}')
  return result
 rows=[];logs={};sessions={}
 for role,ss in assignments.items():
  selected=select(ss,TARGETS[role]);dense_target={'train':60,'val':10,'test':10}[role];dense_logs=set();dense_seen=set()
  for row in selected:
   if len(dense_logs)<dense_target and row['session'] not in dense_seen:dense_logs.add(row['log']);dense_seen.add(row['session'])
  for row in selected:
   if len(dense_logs)>=dense_target:break
   dense_logs.add(row['log'])
  for row in selected:
   log=row['log'];logs[log]=role;sessions[row['session']]=role;frames=load_numeric_metadata(cache/(log+'.pkl'));dest=P/'data/logs'/f'{log}.pkl'
   if not dest.exists():
    with dest.open('wb') as f:pickle.dump(frames,f)
   for j,e in enumerate(row['scenes']):rows.append(dict(e,split=role,dense5=log in dense_logs and j==0,full14=False))
 assert len(logs)==300 and len(rows)==900 and not set(logs)&set(exclusions['logs']);assert not set(sessions)&old_sessions
 result=dict(logs=logs,sessions=sessions,scenes=rows,revision=REV,excluded_prior_logs=exclusions['logs'],excluded_prior_sessions=exclusions['sessions'],selection='200newtrain50newval50newtest logs; all recording sessions unseen in previous studies and disjoint between splits.3current-state-diverse scenes/log >=8s apart. Test includes fresh officialnavtest sessions plus heldoutnavtrain sessions; not purely officialnavtest.',frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));dump(manifest,result);dump(OUT/'data/manifest_sha256.json',dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()));print('NEW_MANIFEST',len(logs),len(sessions),len(rows),flush=True);return result

if __name__=='__main__':
 original.OUT=OUT;original.fetch(reserve_new())
