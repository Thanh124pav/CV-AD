from common import *
import subprocess,calendar
G=R/'intensity_gradient';deadline=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'))
def run(script,*args):subprocess.run([sys.executable,'-u','experiments/gradient_forecasting/'+script,*args],cwd=P,check=True)
while not ((G/'dense_cache.json').exists() and (G/'cache_full.json').exists()) and time.time()<deadline:time.sleep(10)
if time.time()<deadline:run('gradient_dense_heads.py','full');run('gradient_dense_report.py')
while not (G/'checkpoints/verified_joint_both_s2.pt').exists() and time.time()<deadline:time.sleep(10)
if time.time()<deadline:run('gradient_candidates.py')
