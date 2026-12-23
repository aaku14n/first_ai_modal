"""Retrieve an EMA checkpoint directly over the same verified SSH connection as the monitor."""
import base64,hashlib,json,os,re,subprocess,sys,time
from syshost import pod,host,folder
from pathlib import Path

def copy(name,probe=False):
    assert name==('annotations.zip' if probe else 'best10.pt')
    v=pod()
    assert v['id']==host['id'] and v['status']=='RUNNING'
    conf=v['ssh']['proxy']
    assert conf['host']=='ssh.runpod.io' and int(conf['port'])==22 and re.fullmatch('[a-zA-Z0-9_.-]+',conf['username'])
    cmd=['ssh','-tt','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','StrictHostKeyChecking=yes',conf['username']+'@ssh.runpod.io']
    dest=folder/'best-ema.part'
    offset=0 if probe or not dest.is_file() else dest.stat().st_size
    code="""import base64,os,hashlib,json
from pathlib import Path
os.chdir('/workspace/try32-prosody8/run')
name=%r
if name=='best10.pt':assert json.loads(Path('status10.json').read_bytes())['phase']=='Complete'
limit=min(2097152,Path(name).stat().st_size) if name=='annotations.zip' else Path(name).stat().st_size
h=hashlib.sha256()
with open(name,'rb') as f:
 while f.tell()<limit:
  h.update(f.read(min(1<<20,limit-f.tell())))
 print('EMA_START',limit,h.hexdigest(),flush=True)
 f.seek(%d)
 while f.tell()<limit:
  print(base64.b64encode(f.read(min(49152,limit-f.tell()))).decode())
 print('EMA_DONE',flush=True)
"""%(name,offset)
    child=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    try:
        child.stdin.write(("unset HISTFILE; set +o history; stty -echo\npython - <<'EMA'\n"+code+"\nEMA\nexit\n").encode())
        child.stdin.close()
        for line in child.stdout:
            if line.startswith(b'EMA_START '):
                _,length,digest=line.decode().split()
                length=int(length)
                assert offset<=length<=2_000_000_000
                break
        else:raise RuntimeError('Missing header')
        h=hashlib.sha256()
        with open(os.devnull if probe else dest,'ab') as dst:
            for line in child.stdout:
                if line.rstrip()==b'EMA_DONE':break
                chunk=base64.b64decode(line.strip(),validate=True)
                offset+=len(chunk)
                assert offset<=length
                h.update(chunk)
                dst.write(chunk)
            else:raise RuntimeError('Incomplete stream')
        if not probe:
            with dest.open('rb') as f:h=hashlib.file_digest(f,'sha256')
        if offset!=length or digest!=h.hexdigest():
            if not probe:dest.replace(folder/('incomplete-'+str(time.time_ns())+'.part'))
            raise ValueError('Integrity')
        if not probe:
            dest.replace(folder/'best-ema.pt')
            (folder/'best-ema.sha256').write_text(digest+'  best-ema.pt\n')
        print('Verified bytes',length,flush=True)
    finally:
        if child.poll() is None:child.kill()
        child.wait()
if __name__=='__main__':
    probe='--test' in sys.argv
    copy('annotations.zip' if probe else 'best10.pt',probe)
