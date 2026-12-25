"""Freeze executable study scripts and record source/dependency provenance."""
from common import *
OUT=R/'paper_visual_interactions_20261211'
import shutil,hashlib,subprocess

def main():
 snap=OUT/'code_snapshot_v1';snap.mkdir(exist_ok=True);sources=list((P/'experiments/cv_deep').glob('paper_cv_*.py'));sources += [P/'experiments/cv_deep'/n for n in ['common.py','top5_visual_features.py','decision_confidence_interventions.py','late_layer_followup.py']];sources += [P/'experiments'/n for n in ['build_bank.py','v2_canonical.py','gtrs_real.py']];manifest=[]
 for src in sources:
  dest=snap/src.name
  if dest.exists():
   manifest.append(dict(source=str(src),snapshot=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()));continue
  content=src.read_text()
  if src.name=='common.py':content=content.replace("sys.path.insert(0,str(P/'experiments'))","sys.path.append(str(P/'experiments')) # frozen snapshot takes import precedence")
  dest.write_text(content);manifest.append(dict(source=str(src),snapshot=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
 revisions={}
 for name in ['.','NAVSIM-official','GTRS','TOAD/drivor_cem_portable']:
  result=subprocess.run(['git','rev-parse','HEAD'],cwd=P/name,capture_output=True,text=True);revisions[name]=result.stdout.strip() if result.returncode==0 else None
 dump(OUT/'CODE_SNAPSHOT.json',dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sources=manifest,git_revisions=revisions,common_import_adjustment='Keep snapshot before live experiments fallback; numerical code unchanged.',already_running_stages='Initial current-allocation GPU/prepare/oracle stages began from project scripts before snapshot; their outputs andphase checkpoints are retained. No test labels opened.'))
 dump(OUT/'BLINDED_IMPLEMENTATION_NOTES.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_outcomes_not_opened=not(OUT/'TEST_OUTCOME_OPENING.json').exists(),clarifications=['Training3seeds use log-level bootstrap bagging of30train logs, not3identical deterministic fits.','Edited CEM scores matched by positive affine native64 mean/std before unchanged comfortcost, using only current predictions.','Supplemental48scene CV controls include mean-preserving/bilateral blur and equal-cardinality/equalRMS high/low/random Sobel subsets.','Test metadata/images sourced from official test archives, not trainval archive.','Precommit primary endpoint and gain gate unchanged.']))
 print('SNAPSHOT_READY',str(snap),len(manifest),flush=True)

if __name__=='__main__':main()
