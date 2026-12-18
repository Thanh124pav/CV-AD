from common import *
import subprocess
for name in ['fresh','fresh_expanded']:
 root=R/name
 while time.time()<float(os.environ['CV_DEADLINE']):
  if (root/'oracle_complete.json').exists():break
  time.sleep(10)
 else:break
 for stage in ['risk_cem','risk_cem_oracles']:
  with open(R/'logs'/f'{name}_{stage}.log','a') as log:subprocess.run([sys.executable,'-u',f'experiments/confirmation_and_risk/{stage}.py','--root',str(root)],cwd=P,stdout=log,stderr=subprocess.STDOUT,check=True)
print('RISK_CONFIRMATION_READY_NO_ANALYSIS',flush=True)
