import os,subprocess,time,json
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143'
n=len(json.loads((P/'data/manifest.json').read_text())['scenes'])
while len(list((R/'metrics').glob('*_oracle.npz')))<n:
 print('Waiting for oracle cache',len(list((R/'metrics').glob('*_oracle.npz'))),'/',n,flush=True);time.sleep(15)
# Finish GPU feature extraction and masks before head work to avoid contention.
while len(list((R/'metrics').glob('*_visual.npz')))<n:
 print('Waiting for masks',len(list((R/'metrics').glob('*_visual.npz'))),'/',n,flush=True);time.sleep(15)
subprocess.run([os.environ['PY'],'-u',str(P/'experiments/readout_training/train_heads.py')],check=True,cwd=P)
