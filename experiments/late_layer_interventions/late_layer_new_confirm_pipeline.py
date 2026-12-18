from common import *
import subprocess,fcntl,hashlib
NEW=R/'late_confirm_20261211';NEW.mkdir(exist_ok=True);lock=open(NEW/'pipeline.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
pre=dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),primary_method='hybrid_min_risk',fixed_methods=['anchor','original_toad','value_native_calibrated','random_native_calibrated','hybrid_original_risk','hybrid_min_risk'],attention=dict(layer=12,alpha=1.5,patch_fraction=.25,importance='clean native64 top1-runnerup V gradient saliency'),hybrid='Original risk for hybrid_original; min(original,edited) log-risk for hybrid_min; edited TTC/progress/comfort; same CEM5x64elite8seed2. Per-current-native64 mean/std calibration, no labels.',primary_gate='Mean PDMS +0.5point vs originalTOAD, zero-multiplier increase<=0.5pp; supported only if entire-log95%CI lower>0.',cohort='16navtrainlogs not in old12 or prior14; <=10scenes/log, current images only for inference; never fit/tune.',outcomes='Compute/open only after all frozen trajectories. Other methods descriptive controls; no post-outcome method selection.',deadline_utc='2026-12-11 11:45:00 UTC')
if not (NEW/'PRECOMMIT.json').exists():dump(NEW/'PRECOMMIT.json',pre)
def run(script,args=[],env=None):
 with (NEW/(Path(script).stem+'.log')).open('a') as log:return subprocess.run([sys.executable,'-u',script,*args],cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
for attempt in range(1,4):
 rc=run('experiments/late_layer_interventions/late_layer_new_confirm_fetch.py');state=NEW/'fetch_status.json'
 if rc==0 and state.exists() and json.loads(state.read_text()).get('ready'):break
 dump(NEW/'status.json',dict(stage='fetch_retry',attempt=attempt,returncode=rc));time.sleep(10)
else:raise RuntimeError('New confirmation fetch incomplete after3 bounded attempts; partial artifacts retained')
env=dict(os.environ,CV_FRESH_NAME='late_confirm_20261211')
for script,args in [('experiments/confirmation_and_risk/fresh_drivor.py',['--limit','10000']),('experiments/late_layer_interventions/late_layer_new_confirm_cem.py',[])]:
 dump(NEW/'status.json',dict(stage=Path(script).stem))
 cmd=['srun','--jobid='+os.environ.get('CV_PARENT_JOB','69879'),'--overlap','--cpu-bind=none','--ntasks=1','--cpus-per-task=4','bash','-c','cd /mnt/data/thanhpv/CV-AD && source scripts/env.sh && export CV_FRESH_NAME=late_confirm_20261211 && "$PY" -u '+script+' '+' '.join(args)]
 with (NEW/(Path(script).stem+'.log')).open('a') as log:subprocess.run(cmd,cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
dump(NEW/'status.json',dict(stage='oracles_opening'));rc=run('experiments/late_layer_interventions/late_layer_new_confirm_oracles.py');assert rc==0,rc;dump(NEW/'status.json',dict(stage='complete'));print('NEW_CONFIRM_PIPELINE_DONE',flush=True)
