from common import *
import subprocess
G=R/'intensity_gradient'
for script,args in [('gradient_native_context.py',[]),('gradient_heads.py',['--phase','verified','--which','all']),('gradient_report.py',[]),('gradient_candidates.py',[])]:subprocess.run([sys.executable,'-u','experiments/gradient_forecasting/'+script,*args],cwd=P,check=True)
dump(G/'verified_done.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
