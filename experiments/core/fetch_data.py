import concurrent.futures, hashlib, json, pickle, sys, tarfile, time, traceback
from pathlib import Path
import requests
import numpy as np
from omegaconf import OmegaConf
sys.path.insert(0, '/home/thanhpv/autonomous driving')
from planwam_safe_metadata import load_numeric_metadata
P=Path('/mnt/data/thanhpv/CV-AD'); D=P/'data'; R=P/'runs/toad_visual_grounding_20261209_0143'
BASE='https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/a76f840b65e972bc45e56c2adced897498e9a026/'
CFG=Path('/home/thanhpv/autonomous driving/navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter')
allowed=set(OmegaConf.load(CFG/'navtrain.yaml').tokens)
held=set(OmegaConf.load(CFG/'navtest.yaml').log_names)
mapping=json.loads(Path('/home/thanhpv/autonomous driving/planwam-data/sensor-shards.json').read_text())
print('mapping example',str(mapping)[:150],flush=True)
entries=[]; logs=[]
def ingest(path):
    frames=load_numeric_metadata(path)
    log=path.stem
    if log in held: return False
    indices=[i for i in range(3,len(frames)-9) if frames[i]['token'] in allowed and frames[i]['roadblock_ids']]
    selected=[]
    for i in indices:
        if not selected or i-selected[-1]>=8: selected.append(i)
        if len(selected)>=20: break
    if len(selected)<5: return False
    with path.open('wb') as f: pickle.dump(frames,f)
    logs.append(log)
    for i in selected:
        imgs={c:frames[i]['cams'][c]['data_path'] for c in ('CAM_F0','CAM_B0','CAM_L0','CAM_R0')}
        entries.append(dict(token=frames[i]['token'],log=log,index=i,images=imgs))
    print('selected',log,len(selected),flush=True)
    return True
existing=Path('/home/thanhpv/autonomous driving/planwam-data/logs-validated')
for path in existing.glob('*.pkl'):
    target=D/'logs'/path.name
    if not target.exists(): target.write_bytes(path.read_bytes())
    ingest(target)
for cached in sorted((D/'logs').glob('*.pkl')):
    if cached.stem not in logs: ingest(cached)
with requests.get(BASE+'openscene-v1.1/openscene_metadata_trainval.tgz',stream=True,timeout=(30,120)) as response:
    response.raise_for_status()
    with tarfile.open(fileobj=response.raw,mode='r|gz') as ar:
        for m in ar:
            if len(logs)>=12: break
            if not m.isfile() or not m.name.endswith('.pkl') or Path(m.name).stem in logs: continue
            target=D/'logs'/Path(m.name).name
            target.write_bytes(ar.extractfile(m).read())
            try: ingest(target)
            except Exception: traceback.print_exc()
            if len(logs)>=12: break
# Deterministic log split. Last 3 logs test, preceding 2 validation, all others train.
assert len(logs)>=6, logs
ordered=sorted(logs,key=lambda s:hashlib.sha256(('split2:'+s).encode()).hexdigest())
roles={s:('test' if i>=len(ordered)-3 else 'val' if i>=len(ordered)-5 else 'train') for i,s in enumerate(ordered)}
for e in entries: e['split']=roles[e['log']]
manifest={'dataset':'OpenScene navtrain','revision':BASE.split('/resolve/')[1].split('/')[0], 'scope':'log-disjoint development, not official test','logs':roles,'scenes':entries}
(D/'manifest.json').write_text(json.dumps(manifest,indent=2))
(R/'configs/splits.json').write_text(json.dumps(manifest,indent=2))
needed={x for e in entries for x in e['images'].values()}
old=Path('/home/thanhpv/autonomous driving/planwam-data/sensor_blobs')
for name in list(needed):
    p=D/'sensor_blobs'/name; p.parent.mkdir(parents=True,exist_ok=True)
    if (old/name).is_file() and not p.exists(): p.symlink_to(old/name)
    if p.is_file(): needed.remove(name)
# mapping structure keys archive -> logs list
byshard={}
for name in needed:
    log=name.split('/')[0]
    matches=[k for k,v in mapping.items() if log in str(v)]
    if len(matches)!=1: raise RuntimeError((log,matches))
    byshard.setdefault(matches[0],set()).add(name)
print('manifest',len(entries),'scenes',len(logs),'logs; shards',[(k,len(v)) for k,v in byshard.items()],flush=True)
def fetch(item):
    shard, remaining=item
    if not shard.endswith('.tgz'): shard='openscene_sensor_trainval_camera_'+shard.rsplit('_',1)[-1]+'.tgz'
    url=BASE+'openscene-v1.1/openscene_sensor_trainval_camera/'+shard
    for attempt in range(3):
        try:
            with requests.get(url,stream=True,timeout=(30,120)) as resp:
                resp.raise_for_status()
                with tarfile.open(fileobj=resp.raw,mode='r|gz') as ar:
                    for m in ar:
                        if not m.isfile(): continue
                        name=m.name.removeprefix('./').removeprefix('openscene-v1.1/sensor_blobs/').removeprefix('trainval/')
                        if name not in remaining: continue
                        p=D/'sensor_blobs'/name
                        p.parent.mkdir(parents=True,exist_ok=True)
                        p.write_bytes(ar.extractfile(m).read()); remaining.remove(name)
                        if len(remaining)%40==0: print(shard,'remaining',len(remaining),flush=True)
                        if not remaining: break
            if remaining: raise RuntimeError(f'{len(remaining)} missing')
            print('complete',shard,flush=True); return
        except Exception:
            traceback.print_exc(); time.sleep(3)
    raise RuntimeError((shard,len(remaining)))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for result in pool.map(fetch,byshard.items()): pass
print('DATA READY',flush=True)
