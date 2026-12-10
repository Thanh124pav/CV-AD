"""Durable sequential GPU experiment queue; bounded retries, checkpoints and deadline.
Additional jobs can be appended to queue.json atomically. No synthetic utilization load.
"""
from common import *
import subprocess,signal
QUEUE=R/'configs/queue.json';STATE=R/'queue_state.json';DEADLINE=float(os.environ['CV_DEADLINE'])
def main():
 state=json.loads(STATE.read_text()) if STATE.exists() else {'completed':[],'failed':[],'attempts':{}}
 child=None
 def stop(*args):
  if child is not None and child.poll() is None:child.terminate()
  dump(STATE,state);raise SystemExit()
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 while time.time()<DEADLINE:
  queue=json.loads(QUEUE.read_text());pending=[j for j in queue if j['id'] not in state['completed'] and state['attempts'].get(j['id'],0)<2]
  if not pending:
   status('queue_complete',completed=len(state['completed']),failed=state['failed']);return
  job=pending[0];state['running']=job;state['attempts'][job['id']]=state['attempts'].get(job['id'],0)+1;dump(STATE,state)
  print('START',job['id'],job['args'],flush=True)
  with open(R/'logs'/f"{job['id']}.log",'a',buffering=1) as log:
   child=subprocess.Popen([sys.executable,'-u',*job['args']],cwd=P,stdout=log,stderr=subprocess.STDOUT)
   while child.poll() is None and time.time()<DEADLINE:
    state['heartbeat_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());dump(STATE,state);time.sleep(10)
   if child.poll() is None:
    child.terminate()
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.kill();child.wait()
   if child.returncode==0:state['completed'].append(job['id'])
   else:state['failed'].append(dict(id=job['id'],returncode=child.returncode,attempt=state['attempts'][job['id']]))
   state.pop('running',None);dump(STATE,state);print('END',job['id'],child.returncode,flush=True)
 status('deadline_save_buffer',completed=len(state['completed']),failed=state['failed'])
if __name__=='__main__':main()
