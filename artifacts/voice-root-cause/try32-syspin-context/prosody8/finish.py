"""One-shot finish handler bound to the requested pitch + energy experiment."""
import sys, os, time, json, hashlib, subprocess, fcntl
import numpy as np
import soundfile as sf
from control import run,folder
from syshost import pod,p,host
from pathlib import Path
root=folder
bound=host['id']
def read(f):
    return json.loads((root/f).read_bytes())
def same_host():
    if read('test-host.json')['id']!=bound:raise SystemExit('host changed')
def terminal(live):
    s=live['state']
    r=s.get('rd',0)
    if s.get('phase')!='Complete' or r not in range(3,11):return False
    mm=live['metrics']
    if [m['round'] for m in mm]!=list(range(1,r+1)):return False
    early=all(b['loss']>a['loss'] and b['train']<a['train'] for a,b in zip(mm[-3:-1],mm[-2:]))
    return (s['step']==4683*r and s['clips']==74918*r and (r==10 or early)
        and early==s['early']==live['stop'] and all(m['weights']=='EMA' for m in mm)
        and set(live['available'])==set(range(2,r+1,2))|{r})
def verify(live):
    refs=json.loads((root.parent/'large8'/'view7.json').read_bytes())
    checks={}
    for r in live['available']:
        b=(root/f'report{r}.json').read_bytes()
        report=json.loads(b)
        assert report['rd']==r and report['updates']==r*4683 and report['config']==live['config']
        checks[str(r)]=hashlib.sha256(b).hexdigest()
        for row,view,ref in zip(report['samples'],read(f'view{r}.json'),refs,strict=True):
            assert row['id']==view['id']==ref['id'] and row['runs']==view['runs']
            assert row['ref']==ref['ref'] and len(row['runs'])==8
            for name,item in row['runs'].items():
                wave,hz=sf.read(root/f"{row['num']}-{r}-{name}.wav")
                assert hz==24000 and len(wave)==1920*len(item['codes'])
                assert np.isfinite(wave).all() and np.std(wave)>1.e-5
    return checks
def remote_ready(live,checks):
    same_host()
    result=run("""import hashlib
os.chdir(d/'run')
state=json.loads(Path('status10.json').read_bytes())
assert hashlib.sha256(Path('train10.py').read_bytes()).hexdigest()=='cdb173f30e3710760666b435f8209255c5dc4df1d7e4d651c70cf687e05966b9'
idle=not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
send([state,idle,{str(i):hashlib.sha256(Path(f'round{i}.json').read_bytes()).hexdigest() for i in range(2,11) if Path(f'round{i}.json').exists()}])""")
    return result==[live['state'],True,checks]
def watch():
    lock=open(root/'finish.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Watching EMA validation and verified local sample delivery',flush=True)
    saved=False
    requested=False
    checked=None
    deadline=None
    while True:
        try:
            same_host()
            if requested:
                status=pod()['status']
                if status in ('STOPPED','EXITED','TERMINATED'):
                    out=dict(at=time.time(),state=status,best=live['best'],round=live['state']['rd'],
                             early=live['stop'],reports=checked,best_copied=saved)
                    (root/'finished.json').write_text(json.dumps(out))
                    print('A40',status,flush=True)
                    return
                if status=='RUNNING':requested=False
                time.sleep(8)
                continue
            live=read('live.json')
            if live['state']['phase']=='Cancelled':return
            if not terminal(live):
                time.sleep(20)
                continue
            if checked is None:
                checked=verify(live)
                print('All milestone recordings verified',flush=True)
            if not remote_ready(live,checked):
                time.sleep(12)
                continue
            if deadline is None:deadline=time.monotonic()+300
            if not saved and time.monotonic()<deadline:
                task=subprocess.run([sys.executable,'-Bu',str(root/'get_ema.py')],timeout=max(1,deadline-time.monotonic()))
                saved=task.returncode==0 and (root/'best-ema.sha256').is_file()
                if not saved:time.sleep(4)
                continue
            same_host()
            v=pod()
            if v['status']=='RUNNING' and v['id']==bound and 'stop' in v['actions']:
                p.request('POST','/pods/'+bound+'/action',{'action':'stop'})
                requested=True
                print('A40 stop requested. Best EMA copied:',saved,flush=True)
        except Exception as exc:
            print('Retry',type(exc).__name__,flush=True)
        time.sleep(10)
if __name__=='__main__' and sys.argv[1:]==['--arm'] and __debug__:watch()
