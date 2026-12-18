import json
import time
from pathlib import Path
from train_heads_shared_bank import train,R,P
required=[e['token'] for e in json.loads((P/'data/manifest.json').read_text())['scenes'] if e['split']!='test']
while not all((R/'metrics'/f'{t}_oracle.npz').exists() for t in required):print('WAIT fallback labels',flush=True);time.sleep(15)
for seed in [2,3,5]:
 for region in ['zero','multiscale']:train(12,region,'expanded',seed,80)
