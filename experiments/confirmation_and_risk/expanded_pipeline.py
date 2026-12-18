from common import *
import subprocess
FRESH=R/'fresh_expanded';deadline=float(os.environ['CV_DEADLINE'])
while time.time()<deadline:
 path=FRESH/'fetch_status.json'
 if path.exists():
  state=json.loads(path.read_text())
  if state.get('ready'):break
  raise SystemExit('Expanded image fetch incomplete; check fetch_status.json')
 time.sleep(10)
else:raise SystemExit('Allocation save buffer reached')
env=dict(os.environ,CV_FRESH_NAME='fresh_expanded')
for name,args in [('drivor',['experiments/confirmation_and_risk/fresh_drivor.py']),('gtrs',['experiments/confirmation_and_risk/fresh_gtrs.py']),('common',['experiments/confirmation_and_risk/fresh_drivor.py','--common']),('oracles',['experiments/confirmation_and_risk/fresh_oracles.py'])]:
 with open(R/'logs'/f'expanded_{name}.log','a') as log:
  subprocess.run([sys.executable,'-u',*args],env=env,cwd=P,stdout=log,stderr=subprocess.STDOUT,check=True)
print('EXPANDED_CONFIRMATION_CACHE_READY',flush=True)
