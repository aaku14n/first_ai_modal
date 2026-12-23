"""Bind this pilot to its own A40 and keep the original host pointer file intact."""
import os,json,time
from pathlib import Path
from ops import h,p,R,remote
folder=Path(__file__).resolve().parent
os.umask(0o077)
h.POINTER=folder/'test-host.json'
host=json.loads(h.POINTER.read_bytes())
assert host['id']!=json.loads((R/'host.json').read_bytes())['id']
def pod():
    v=p.get(host['id'])
    assert v['name']==host['name'] and v['name'].startswith('syspin-male-m8-')
    assert v['gpu']['id']=='NVIDIA A40' and v['gpu']['count']==1 and v['cost']<=.59
    return v
def report(phase,**fields):
    x=dict(phase=phase,at=time.time(),**fields)
    f=folder/'new-status.tmp';f.write_text(json.dumps(x));f.replace(folder/'new-status.json')
    print(phase,fields,flush=True)
