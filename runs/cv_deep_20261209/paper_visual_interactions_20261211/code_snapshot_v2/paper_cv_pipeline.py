"""Durable resumable paper pipeline, parallel I/O/GPU/oracles with gated outcomes."""
import os,sys,time,json,subprocess,traceback,signal
from pathlib import Path
ROOT=Path('/mnt/data/thanhpv/CV-AD');OUT=ROOT/'runs/cv_deep_20261209/paper_visual_interactions_20261211';CODE=Path(__file__).resolve().parent

def dump(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)

def handoff_manual_stages():
 # Called only by the successor Slurm job. PID+start-time guards prevent
 # signalling unrelated work if the original allocation processes are gone.
 path=OUT/'MANUAL_HANDOFF.json'
 if not path.exists() or not os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOB_ID')=='69879':return
 ledger=json.loads(path.read_text());stopped=[]
 for entry in ledger['processes']:
  pid=entry['pid'];stat=Path(f'/proc/{pid}/stat')
  try:
   if stat.read_text().split()[21]!=entry['start_ticks']:continue
   if Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\x00',' ')!=entry['command']:continue
   # Include outstanding oracle workers to avoid concurrent writes on resume.
   family={pid};changed=True
   while changed:
    changed=False
    for status in Path('/proc').glob('[0-9]*/stat'):
     try:
      fields=status.read_text().split();child=int(fields[0]);parent=int(fields[3])
      if parent in family and child not in family:family.add(child);changed=True
     except (OSError,ValueError,IndexError):pass
   for target in sorted(family,reverse=True):
    try:os.kill(target,signal.SIGTERM);stopped.append(target)
    except ProcessLookupError:pass
  except (OSError,ValueError,IndexError):continue
 time.sleep(3);dump(OUT/'MANUAL_HANDOFF_DONE.json',dict(successor_job=os.environ.get('SLURM_JOB_ID'),terminated_old_stage_pids=stopped));print('MANUAL_HANDOFF',stopped,flush=True)

def main():
 handoff_manual_stages()
 OUT.mkdir(exist_ok=True);jobs={};handles=[]
 def launch(name,script,args=[]):
  log=(OUT/(name+'.log')).open('a',buffering=1);handles.append(log);p=subprocess.Popen([sys.executable,'-u',str(CODE/script),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);jobs[name]=p;print('PIPELINE_STARTED',name,p.pid,flush=True)
 def finished(name):return name in jobs and jobs[name].poll()==0
 try:
  subprocess.run([sys.executable,str(CODE/'paper_cv_protocol.py')],cwd=ROOT,check=True)
  launch('fetch','paper_cv_prepare.py');launch('gpu','paper_cv_worker.py');launch('oracle_trainval','paper_cv_oracles.py',['--split','trainval']);launch('policy','paper_cv_policy.py');launch('oracle_test','paper_cv_oracles.py',['--split','test'])
  while True:
   states={name:p.poll() for name,p in jobs.items()};bad={k:v for k,v in states.items() if v not in [None,0]}
   if bad:raise RuntimeError(f'Child stage failed:{bad}')
   if finished('gpu') and 'cv_controls' not in jobs:launch('cv_controls','paper_cv_controls.py')
   if finished('cv_controls') and finished('policy') and 'cem_gpu' not in jobs:launch('cem_gpu','paper_cv_downstream.py')
   if finished('cem_gpu') and 'gtrs' not in jobs:launch('gtrs','paper_cv_cross_scorer.py')
   if (OUT/'CEM_PREDICTIONS_DONE.json').exists() and 'cem_oracles' not in jobs:launch('cem_oracles','paper_cv_cem_oracles.py')
   if finished('oracle_test') and finished('cem_oracles') and finished('gtrs'):
    subprocess.run([sys.executable,'-u',str(CODE/'paper_cv_analysis.py')],cwd=ROOT,check=True,stdout=(OUT/'analysis.log').open('a'),stderr=subprocess.STDOUT);break
   dump(OUT/'pipeline_status.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),slurm_job=os.environ.get('SLURM_JOB_ID'),process_status=states,complete_scenes=len(list((OUT/'scenes').glob('*/DONE.json'))),trainval_oracles=len(list((OUT/'oracle/train').glob('*.npz')))+len(list((OUT/'oracle/val').glob('*.npz'))),test_predictions=len(list((OUT/'predictions/test').glob('*.npz'))),test_oracles=len(list((OUT/'oracle/test').glob('*.npz')))));time.sleep(20)
 except BaseException as exc:
  dump(OUT/'STUDY_FAILED.json',dict(error=repr(exc),traceback=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  for p in jobs.values():
   if p.poll() is None:
    try:os.killpg(p.pid,15)
    except ProcessLookupError:pass
  raise
 finally:
  for handle in handles:handle.close()

if __name__=='__main__':main()
