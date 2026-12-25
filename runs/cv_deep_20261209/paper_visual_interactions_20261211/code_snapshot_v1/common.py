import sys,json,os,time
from pathlib import Path
import numpy as np
import torch
P=Path('/mnt/data/thanhpv/CV-AD'); OLD=P/'runs/toad_visual_grounding_20261209_0143_v2'; R=P/'runs/cv_deep_20261209'
sys.path.append(str(P/'experiments')) # frozen snapshot takes import precedence
ROWS=json.loads((P/'data/manifest.json').read_text())['scenes']
def dump(path,obj):
 path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=True));temp.replace(path)
def status(stage,**kw):
 dump(R/'status.json',dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=os.getpid(),**kw))
def pair_accuracy(s,y,source=None):
 s=np.asarray(s);y=np.asarray(y);i,j=np.triu_indices(len(y),1);ok=np.abs(y[i]-y[j])>1e-6
 if source is not None:ok &= (source[i]!='native')&(source[j]!='native')
 if not ok.any():return float('nan')
 ds=s[i[ok]]-s[j[ok]];dy=y[i[ok]]-y[j[ok]]
 return float(np.where(abs(ds)<1e-8,.5,ds*dy>0).mean())
