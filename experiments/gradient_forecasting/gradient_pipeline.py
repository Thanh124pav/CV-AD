from common import *
import subprocess,calendar
G=R/'intensity_gradient';deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'))
def call(script,*args):
 command=[sys.executable,'-u','experiments/gradient_forecasting/'+script,*args];print('GRAD_STAGE',command,flush=True);subprocess.run(command,cwd=P,check=True)
while not (G/'cache_pilot.json').exists() and time.time()<deadline:time.sleep(10)
if time.time()>=deadline:raise SystemExit(0)
call('gradient_smoke.py')
call('gradient_heads.py','--phase','pilot','--which','all')
call('gradient_report.py')
# Full refresh uses only same precommitted old logs, never sealed confirmation logs.
while time.time()<deadline:
 statusfile=G/'fetch_status.json'
 if statusfile.exists():
  state=json.loads(statusfile.read_text())
  if state['ready']:break
  service=json.loads((R/'gradient_fetch.service.json').read_text())
  if service['status']=='failed':break
 time.sleep(20)
if time.time()<deadline-600:
 call('gradient_cache.py','full');call('gradient_heads.py','--phase','full','--which','all');call('gradient_report.py')
dump(G/'pipeline_done.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
