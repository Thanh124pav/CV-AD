from common import *
import subprocess
while time.time()<float(os.environ['CV_DEADLINE']):
 p=R/'temporal/fetch_status.json'
 if p.exists():
  if json.loads(p.read_text()).get('ready'):break
  raise SystemExit('Temporal image fetch incomplete')
 time.sleep(10)
for stage in ['temporal_cache','temporal_heads']:
 with open(R/'logs'/f'{stage}.log','a') as log:subprocess.run([sys.executable,'-u',f'experiments/representation_adaptation/{stage}.py'],cwd=P,stdout=log,stderr=subprocess.STDOUT,check=True)
