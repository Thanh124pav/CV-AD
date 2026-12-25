from common import *
import calendar,signal
G=R/'intensity_gradient';resume=calendar.timegm(time.strptime('2026-12-09 12:55:00','%Y-%m-%d %H:%M:%S'))
while time.time()<resume:time.sleep(min(20,resume-time.time()))
state=json.loads((R/'durable_state.json').read_text())['jobs']['representation_training']
if state['status']=='running':
 try:os.kill(state['pid'],signal.SIGCONT);print('OLD_REPRESENTATION_RESUMED',state['pid'],flush=True)
 except ProcessLookupError:pass
