"""Reserve unseen navtrain LOGS for final confirmation; never add to training.
Stream only required images; bounded download time, no archive extraction.
"""
from common import *
import pickle,tarfile,requests,concurrent.futures,hashlib
from omegaconf import OmegaConf
FRESH=R/os.environ.get('CV_FRESH_NAME','fresh');FD=FRESH/'data';FD.mkdir(parents=True,exist_ok=True)
for directory in ['logs','sensor_blobs']:
 link=FD/directory
 if not link.exists():link.symlink_to(P/'data'/directory,target_is_directory=True)
manifest=FD/'manifest.json'
if not manifest.exists():
 cfg=Path('/home/thanhpv/autonomous driving/navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter');allowed=set(OmegaConf.load(cfg/'navtrain.yaml').tokens);held=set(OmegaConf.load(cfg/'navtest.yaml').log_names);known={e['log'] for e in ROWS};rows=[];logs={}
 for path in sorted((P/'data/logs').glob('*.pkl')):
  if path.stem in known or path.stem in held:continue
  frames=pickle.load(open(path,'rb'));indices=[]
  for i in range(3,len(frames)-10):
   if frames[i]['token'] in allowed and frames[i]['roadblock_ids'] and (not indices or i-indices[-1]>=8):indices.append(i)
   if len(indices)>=10:break
  if len(indices)<3:continue
  logs[path.stem]='confirmation'
  for i in indices:rows.append(dict(token=frames[i]['token'],log=path.stem,index=i,split='confirmation',images={c:frames[i]['cams'][c]['data_path'] for c in ['CAM_F0','CAM_B0','CAM_L0','CAM_R0']}))
 dump(manifest,dict(dataset='OpenScene navtrain reserved unseen logs',logs=logs,scenes=rows,frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),purpose='Final validation-selected confirmation ONLY; never fit or select with these labels.'))
 dump(FRESH/'manifest_hash.json',dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
m=json.loads(manifest.read_text());needed={path for e in m['scenes'] for path in e['images'].values() if not (P/'data/sensor_blobs'/path).exists()};mapping=json.loads(Path('/home/thanhpv/autonomous driving/planwam-data/sensor-shards.json').read_text());byshard={}
for name in needed:
 matches=[k for k,v in mapping.items() if name.split('/')[0] in str(v)]
 if len(matches)!=1:raise RuntimeError((name,matches))
 byshard.setdefault(matches[0],set()).add(name)
print('FRESH_RESERVED',len(m['scenes']),'logs',len(m['logs']),'images_missing',len(needed),flush=True)
BASE='https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/a76f840b65e972bc45e56c2adced897498e9a026/openscene-v1.1/openscene_sensor_trainval_camera/'
def fetch(item):
 shard,remaining=item;archive='openscene_sensor_trainval_camera_'+shard.rsplit('_',1)[-1]+'.tgz';start=time.time();downloaded=0
 with requests.get(BASE+archive,stream=True,timeout=(30,90)) as response:
  response.raise_for_status()
  with tarfile.open(fileobj=response.raw,mode='r|gz') as ar:
   for entry in ar:
    if time.time()-start>2400:raise TimeoutError('40 minute bounded shard scan')
    if not entry.isfile():continue
    name=entry.name.removeprefix('./').removeprefix('openscene-v1.1/sensor_blobs/').removeprefix('trainval/')
    if name not in remaining:continue
    target=P/'data/sensor_blobs'/name;target.parent.mkdir(parents=True,exist_ok=True);content=ar.extractfile(entry).read();temporary=target.with_suffix('.download');temporary.write_bytes(content);temporary.replace(target);remaining.remove(name);downloaded+=len(content)
    print('FRESH_IMAGE',shard,'remaining',len(remaining),flush=True)
    if not remaining:break
 if remaining:raise RuntimeError(f'{shard}: missing {len(remaining)}')
 return dict(shard=shard,bytes_saved=downloaded,seconds=time.time()-start)
results=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(fetch,item) for item in byshard.items()]
 for f in futures:
  try:results.append(f.result())
  except Exception as ex:results.append(dict(error=repr(ex)))
missing=[name for name in {path for e in m['scenes'] for path in e['images'].values()} if not (P/'data/sensor_blobs'/name).exists()]
dump(FRESH/'fetch_status.json',dict(results=results,missing=missing,ready=not missing,scenes=len(m['scenes'])))
print('FRESH_FETCH_DONE','missing',len(missing),flush=True)
