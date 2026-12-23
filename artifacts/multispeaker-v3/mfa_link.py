"""Use the pinned SSH proxy of this run. Print only structured operational counters."""
import subprocess, re, json, textwrap, base64
from pilot import p,h,read
def connect(program):
 a=read(h.POINTER);pod=p.get(a['id'])
 assert pod['name']==a['name'] and pod['status']=='RUNNING'
 proxy=pod['ssh']['proxy']
 assert proxy['host']=='ssh.runpod.io' and re.fullmatch('[a-zA-Z0-9_.-]+',proxy['username']) and int(proxy['port'])==22
 cmd=['ssh','-tt','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','StrictHostKeyChecking=yes',proxy['username']+'@'+proxy['host']]
 script='unset HISTFILE; set +o history; stty -echo\npython - <<\'MFAPROBE\'\n'+program+'\nMFAPROBE\nexit\n'
 result=subprocess.run(cmd,input=script,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=40)
 for line in result.stdout.splitlines():
  if line.startswith('MFAV3 '):return json.loads(line[6:])
 for signal in ('Permission denied','Host key verification failed','Connection refused','Connection timed out','not support','Connection closed','No such file','not running','not available','Could not resolve','No such container'):
  if signal.lower() in result.stdout.lower():raise RuntimeError(signal)
 raise RuntimeError('No MFA response, SSH exit '+str(result.returncode))
if __name__=='__main__':
 print(connect("""from pathlib import Path
import json,os
base=Path('/workspace/voice-jobs/production')
work=base/'mfawork/fit'
print('MFAV3 '+json.dumps(dict(work=work.is_dir(),dictionary=(base/'words.dict').is_file(),sat=(work/'sat').exists(),quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip() if Path('/sys/fs/cgroup/cpu.max').exists() else None,available=len(os.sched_getaffinity(0)))))"""))
