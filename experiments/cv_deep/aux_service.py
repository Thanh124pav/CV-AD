"""Locked bounded-retry wrapper for independent supplemental experiment steps."""
from common import *
import argparse,subprocess,fcntl
p=argparse.ArgumentParser();p.add_argument('script');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args();name=Path(a.script).stem;lock=open(R/f'{name}.service.lock','w')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('Auxiliary service already running')
for attempt in range(1,4):
 state=dict(script=a.script,service_pid=os.getpid(),slurm_job=os.environ.get('SLURM_JOB_ID'),slurm_step=os.environ.get('SLURM_STEP_ID'),attempt=attempt,status='running',started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));child=subprocess.Popen([sys.executable,'-u',a.script,*a.args],cwd=P);state['child_pid']=child.pid;dump(R/f'{name}.service.json',state);code=child.wait();state.update(returncode=code,status='completed' if code==0 else 'failed',ended_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));dump(R/f'{name}.service.json',state)
 if code==0 or time.time()>float(os.environ['CV_DEADLINE'])-300:break
 time.sleep(10)
raise SystemExit(code)
