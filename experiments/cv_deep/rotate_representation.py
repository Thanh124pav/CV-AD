"""Load revised queue only after current config completes; preserve completed runs."""
from common import *
import signal
while time.time()<float(os.environ['CV_DEADLINE'])-1800:
 if (R/'metrics/rep_lora_both_pair_s2.json').exists():
  state=json.loads((R/'durable_state.json').read_text());job=state['jobs']['representation_training']
  if job['status']=='running' and job['attempts']==1:
   os.kill(job['pid'],signal.SIGTERM);dump(R/'representation_queue_rotation.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),reason='Prioritize three-seed pair-loss ablations, then hardtop and LR/aux sweeps. Enable optimizer/RNG resume after each validation checkpoint.',previous_pid=job['pid']));print('QUEUE_ROTATED_AFTER_COMPLETE_CONFIG',flush=True)
  break
 time.sleep(1)
