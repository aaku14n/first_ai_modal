import sys,time,subprocess
from pathlib import Path
s=Path(__file__).resolve().parent
for i in range(6):
 if not (s/'test-host.json').exists():
  subprocess.run([sys.executable,'-B',str(s/'reserve_new.py')],check=True)
 if (s/'test-host.json').exists():break
 if i<5:time.sleep(16)
else:raise SystemExit('no capacity')
from control import run,pod
from bridge import submit,signed,orig
for _ in range(55):
 try:
  if pod()['status']=='RUNNING' and run('send(True)'):break
 except Exception:pass
 time.sleep(4)
else:raise TimeoutError
submit('boot.py',dict(url=signed(orig['object_key']),sha=orig['sha256']),guard="assert not Path('boot.log').exists()")
