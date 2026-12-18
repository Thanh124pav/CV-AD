"""Independent Slurm-step experiment service; survives Codex tool/turn cleanup.
Bounded retries, lock, heartbeat, per-stage logs; resource monitor/final confirmation.
"""
from common import *
import subprocess,fcntl,signal
lock=open(R/'durable.lock','w')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('Another durable experiment service owns the lock')
DEADLINE=float(os.environ['CV_DEADLINE']);jobs=[
 ('representation_training',['experiments/representation_adaptation/representation_training.py','--configs',str(R/'configs/representation.json')]),
 ('temporal_pipeline',['experiments/representation_adaptation/temporal_pipeline.py']),
 ('summary_heads',['experiments/representation_adaptation/summary_heads.py']),
 ('component_controls',['experiments/cv_diagnostics/component_controls.py']),
 ('attribution',['experiments/cv_diagnostics/attribution.py']),
 ('risk_pipeline',['experiments/confirmation_and_risk/risk_pipeline.py']),
 ('report',['experiments/cv_diagnostics/report.py','--watch']),
 ('monitor_finalize',['experiments/core/monitor_finalize.py'])]
state=dict(service_pid=os.getpid(),ppid=os.getppid(),slurm_job=os.environ.get('SLURM_JOB_ID'),slurm_step=os.environ.get('SLURM_STEP_ID'),started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),jobs={});children={};files={}
for name,args in jobs:state['jobs'][name]=dict(args=args,attempts=0,status='pending')
def launch(name):
 item=state['jobs'][name];files[name]=open(R/'logs'/f'{name}.durable.log','a',buffering=1);child=subprocess.Popen([sys.executable,'-u',*item['args']],cwd=P,stdout=files[name],stderr=subprocess.STDOUT);children[name]=child;item.update(pid=child.pid,status='running',attempts=item['attempts']+1,last_start=time.time())
for name,args in jobs:launch(name)
while True:
 now=time.time();state['heartbeat_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
 for name,child in list(children.items()):
  item=state['jobs'][name];code=child.poll()
  if code is None:continue
  files[name].close();item.update(returncode=code,status='completed' if code==0 else 'failed');children.pop(name)
  if code!=0 and item['attempts']<3 and now<DEADLINE-300:launch(name)
 dump(R/'durable_state.json',state)
 if not children:break
 if now>DEADLINE+1080:
  for child in children.values():child.terminate()
  break
 time.sleep(10)
state['finished_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());dump(R/'durable_state.json',state)
