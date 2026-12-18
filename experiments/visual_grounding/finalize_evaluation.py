import os,time,subprocess,json
from pathlib import Path
P=Path('/mnt/data/thanhpv/CV-AD');R=P/'runs/toad_visual_grounding_20261209_0143_v2';OLD=P/'runs/toad_visual_grounding_20261209_0143'
required=['selected_depths.json','selected_gtrs_depths.json','selected_drivor_decoder_depths.json']
while len(list((R/'checkpoints').glob('*.pt')))<72 or not all((R/'configs'/s).exists() for s in required):
 print('WAIT FITS',len(list((R/'checkpoints').glob('*.pt'))),'/72',flush=True);time.sleep(15)
with (OLD/'evaluate_v2.log').open('w') as f:
 subprocess.run([os.environ['PY'],'-u',str(P/'experiments/visual_grounding/evaluate_study.py')],cwd=P,stdout=f,stderr=subprocess.STDOUT,check=True)
(R/'EVALUATION_DONE').write_text('Canonical v2 held-out metrics complete; selection/gates used validation only.\n')
print('EVALUATION COMPLETE',flush=True)
