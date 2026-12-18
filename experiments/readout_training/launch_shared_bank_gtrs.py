import json
import time,subprocess,os
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2'
required=[e['token'] for e in json.loads((P/'data/manifest.json').read_text())['scenes'] if e['split']!='test']
while not all((R/'cross_bank'/f'{t}_oracle.npz').exists() for t in required):
 print('WAIT V2 GTRS labels',len(list((R/'cross_bank').glob('*_oracle.npz'))),flush=True);time.sleep(15)
subprocess.run([os.environ['PY'],'-u',str(P/'experiments/readout_training/train_gtrs_heads_shared_bank.py')],check=True,cwd=P)
