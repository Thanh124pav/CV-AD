"""Expand independent confirmation to 12 additional navtrain logs, before label access.
Separate immutable manifest from initial two-log reserve; never use for fitting.
"""
from common import *
import requests,tarfile,pickle,hashlib
from omegaconf import OmegaConf
sys.path.insert(0,'/home/thanhpv/autonomous driving')
from planwam_safe_metadata import load_numeric_metadata
FRESH=R/'late_confirm_20261211';FD=FRESH/'data';FD.mkdir(parents=True,exist_ok=True)
for name in ['logs','sensor_blobs']:
 if not (FD/name).exists():(FD/name).symlink_to(P/'data'/name,target_is_directory=True)
manifest=FD/'manifest.json'
if not manifest.exists():
 cfg=Path('/home/thanhpv/autonomous driving/navsim-v1.1/navsim/planning/script/config/common/train_test_split/scene_filter');allowed=set(OmegaConf.load(cfg/'navtrain.yaml').tokens);held=set(OmegaConf.load(cfg/'navtest.yaml').log_names);known={e['log'] for e in ROWS};known.update(json.loads((R/'fresh/data/manifest.json').read_text())['logs']);known.update(json.loads((R/'fresh_expanded/data/manifest.json').read_text())['logs']);logs={};rows=[];start=time.time();url='https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/a76f840b65e972bc45e56c2adced897498e9a026/openscene-v1.1/openscene_metadata_trainval.tgz'
 with requests.get(url,stream=True,timeout=(30,120)) as response:
  response.raise_for_status()
  with tarfile.open(fileobj=response.raw,mode='r|gz') as ar:
   for member in ar:
    if time.time()-start>1200:raise TimeoutError('bounded metadata scan')
    if len(logs)>=16:break
    if not member.isfile() or not member.name.endswith('.pkl'):continue
    log=Path(member.name).stem
    if log in known or log in held:continue
    temporary=R/'late_confirm_metadata_scan.pkl';temporary.write_bytes(ar.extractfile(member).read())
    try:frames=load_numeric_metadata(temporary)
    except Exception:continue
    indices=[]
    for i in range(3,len(frames)-10):
     if frames[i]['token'] in allowed and frames[i]['roadblock_ids'] and (not indices or i-indices[-1]>=8):indices.append(i)
     if len(indices)>=10:break
    if len(indices)<3:continue
    target=P/'data/logs'/f'{log}.pkl'
    if not target.exists():
     with target.open('wb') as f:pickle.dump(frames,f)
    logs[log]='confirmation'
    for i in indices:rows.append(dict(token=frames[i]['token'],log=log,index=i,split='confirmation',images={c:frames[i]['cams'][c]['data_path'] for c in ['CAM_F0','CAM_B0','CAM_L0','CAM_R0']}))
    print('NEW_CONFIRM_RESERVED_LOG',len(logs),log,'scenes',len(indices),flush=True)
 dump(manifest,dict(dataset='OpenScene navtrain additional independent confirmation',logs=logs,scenes=rows,frozen_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),purpose='Never fit/tune. New16log confirmation after all Dec11 development; no logs shared with old12 or prior14. Fixed five CEM methods; never fit/tune on these outcomes.'))
 dump(FRESH/'manifest_hash.json',dict(sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
os.environ['CV_FRESH_NAME']='late_confirm_20261211'
# Reuse bounded, explicit-member image streaming downloader; existing manifest immutable.
import fresh_fetch
