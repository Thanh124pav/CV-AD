from common import *
import subprocess,calendar
stop=calendar.timegm(time.strptime('2026-12-09 12:57:00','%Y-%m-%d %H:%M:%S'))
while time.time()<stop:
 state=json.loads((R/'noncritical_tokens.service.json').read_text())
 subprocess.run([sys.executable,'experiments/visual_feature_interventions/noncritical_analysis.py'],cwd=P,check=True)
 if state['status']!='running':break
 time.sleep(45)
