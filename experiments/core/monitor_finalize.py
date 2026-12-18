"""Resource log + final fresh confirmation at save buffer; no synthetic GPU load."""
from common import *
import subprocess,csv
DEADLINE=float(os.environ['CV_DEADLINE'])
usage=R/'resource_usage.csv'
with usage.open('a',buffering=1) as f:
 writer=csv.writer(f)
 if usage.stat().st_size==0:writer.writerow(['utc','gpu_util_percent','gpu_memory_MiB','power_W','queue_stage'])
 while time.time()<DEADLINE:
  try:
   value=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(', ');queue=json.loads((R/'queue_state.json').read_text());writer.writerow([time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),*value,queue.get('running',{}).get('id','none')])
  except Exception as ex:print('MONITOR_ERROR',repr(ex),flush=True)
  time.sleep(30)
print('FINAL_CONFIRMATION_START',flush=True)
with open(R/'logs/final_confirmation.log','a') as log:
 result=subprocess.run([sys.executable,'-u','experiments/confirmation_and_risk/final_confirmation.py'],cwd=P,stdout=log,stderr=subprocess.STDOUT)
with open(R/'logs/final_report.log','a') as log:subprocess.run([sys.executable,'-u','experiments/cv_diagnostics/report.py'],cwd=P,stdout=log,stderr=subprocess.STDOUT)
dump(R/'FINAL_STATUS.json',dict(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),confirmation_returncode=result.returncode,queue=json.loads((R/'queue_state.json').read_text()),note='Inspect INSIGHTS.md, CONFIRMATION.md and raw CIs; no online benefit claimed without downstream validation.'))
print('FINALIZED',result.returncode,flush=True)
