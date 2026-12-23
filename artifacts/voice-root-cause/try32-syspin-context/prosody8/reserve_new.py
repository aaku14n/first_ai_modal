"""Allocate only one new secure A40, never start the original server."""
from ops import p,h,R
import fcntl,os,sys,time,json,secrets
from pathlib import Path
os.umask(0o077)
folder=Path(__file__).resolve().parent
path=folder/'test-host.json'
lock=(folder/'reserve.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert h.GPU=='NVIDIA A40'
def reserve():
    assert not path.exists()
    pods=p.request('GET','/pods')
    assert not (pods.get('pagination') or {}).get('hasNextPage')
    assert all(x['status'] in ('EXITED','TERMINATED','STOPPED') for x in pods['pods'])
    g=next(x for x in p.request('GET','/catalog/gpus?include=AVAILABILITY&product=POD')['gpus'] if x['id']==h.GPU)
    assert g['secure'] and g['price']['secure']<=.59
    name='syspin-male-m8-'+secrets.token_hex(5)
    spec=dict(name=name,image=h.IMAGE,cloud='SECURE',disk=32,entrypoint=['python','-c','import signal; signal.pause()'],cmd=[],ports=[],restarts=dict(policy='NEVER',terminateOnExit=False),gpu=dict(id=h.GPU,count=1,minCudaVersion='12.8',minRamPerGpu=31),env=dict(OMP_NUM_THREADS='2'))
    with path.open('x') as f:json.dump(dict(name=name,start=time.time()),f)
    try:pod=p.create(spec)
    except Exception as err:
        pod=p.find(name)
        if not pod:
            if getattr(err,'capacity',False):
                path.rename(folder/(name+'.unavailable'))
                print('A40 placement declined: no capacity',flush=True)
                return False
            print('allocation unresolved',type(err).__name__,getattr(err,'status',None))
            raise SystemExit(2)
    assert pod['id']!=json.loads((R/'host.json').read_bytes())['id'] and pod['name']==name
    path.write_text(json.dumps(dict(id=pod['id'],name=name,start=time.time())))
    print('new server',pod['status'],pod['cost'],pod['gpu']['count'],pod['gpu']['id'],flush=True)
    return True
if __name__=='__main__': reserve()
