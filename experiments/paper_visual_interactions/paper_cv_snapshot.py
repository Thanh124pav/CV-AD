"""Freeze executable study scripts and record source/dependency provenance."""
from common import *
OUT=R/'paper_visual_interactions_20261211'
import shutil,hashlib,subprocess

def main():
 snap=OUT/'code_snapshot_v2';snap.mkdir(exist_ok=True);sources=list((P/'experiments/paper_visual_interactions').glob('paper_cv_*.py'));sources += [P/'experiments/core/common.py',P/'experiments/visual_feature_interventions/top5_visual_features.py',P/'experiments/decision_refinement/decision_confidence_interventions.py',P/'experiments/late_layer_interventions/late_layer_followup.py'];sources += [P/'experiments/core/build_bank.py',P/'experiments/core/oracle_navsim_official_raw_pdms.py',P/'experiments/cross_architecture/gtrs_real.py'];manifest=[]
 for src in sources:
  dest=snap/src.name
  if dest.exists():
   manifest.append(dict(source=str(src),snapshot=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()));continue
  content=src.read_text()
  if src.name=='common.py':content=content.replace("sys.path.insert(0,str(P/'experiments'))","sys.path.append(str(P/'experiments')) # frozen snapshot takes import precedence")
  dest.write_text(content);manifest.append(dict(source=str(src),snapshot=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest()))
 models={}
 for path in [P/'TOAD/drivor_cem_portable/checkpoints/epoch_29_54.6.ckpt',P/'weights_fixed/gtrs_aug_vov.ckpt',P/'weights_fixed/gtrs_teacher_backbone.pt',P/'GTRS/traj_final/8192.npy']:
  h=hashlib.sha256()
  with path.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  models[str(path)]=dict(sha256=h.hexdigest(),bytes=path.stat().st_size)
 dump(OUT/'MODEL_INPUT_HASHES.json',models)
 revisions={}
 for name in ['.','NAVSIM-official','GTRS','TOAD/drivor_cem_portable']:
  result=subprocess.run(['git','rev-parse','HEAD'],cwd=P/name,capture_output=True,text=True);revisions[name]=result.stdout.strip() if result.returncode==0 else None
 dump(OUT/'CODE_SNAPSHOT.json',dict(created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),sources=manifest,git_revisions=revisions,common_import_adjustment='Keep snapshot before live experiments fallback; numerical code unchanged.',already_running_stages='Initial current-allocation GPU/prepare/oracle stages began from project scripts before snapshot; their outputs andphase checkpoints are retained. No test labels opened.'))
 dump(OUT/'BLINDED_IMPLEMENTATION_NOTES.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),test_outcomes_not_opened=not(OUT/'TEST_OUTCOME_OPENING.json').exists(),clarifications=['Training3seeds use log-level bootstrap bagging of30train logs, not3identical deterministic fits.','Edited CEM scores matched by positive affine native64 mean/std before unchanged comfortcost, using only current predictions.','Supplemental48scene CV controls include mean-preserving/bilateral blur and equal-cardinality/equalRMS high/low/random Sobel subsets.','Test metadata/images sourced from official test archives, not trainval archive.','Empty-target fallback predicts zero rather than inventing good-vs-better labels for stationary scenes.','CEM score scale uses1 when either native score standard deviation is degenerate.','Expanded exploratory mechanism tables retain conditional sign flips and matched CV structure controls.','Precommit primary endpoint and gain gate unchanged.']))
 print('SNAPSHOT_READY',str(snap),len(manifest),flush=True)

if __name__=='__main__':main()
