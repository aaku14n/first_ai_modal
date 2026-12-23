from ops import *
import subprocess,hashlib,io,wave,re
a=read(h.POINTER);pod=p.get(a['id'])
assert pod['name']==a['name'] and pod['status']=='RUNNING'
proxy=pod['ssh']['proxy']
assert proxy['host']=='ssh.runpod.io' and re.fullmatch('[a-zA-Z0-9_.-]+',proxy['username']) and int(proxy['port'])==22
cmd=['ssh','-tt','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ForwardAgent=no','-o','ClearAllForwardings=yes','-o','StrictHostKeyChecking=yes',proxy['username']+'@ssh.runpod.io']
step=int(sys.argv[1])
live=read(R/'m32-live.json')
assert step in live['evaluation_steps']
out=R/'m32-samples'/str(step);out.mkdir(parents=True,exist_ok=True)
meta=out/'panel.json'
need=not meta.exists() or any(not (out/f'{i}.wav').exists() for i in range(1,17))
original=out.parent/'original';original.mkdir(exist_ok=True)
refs=not all((original/f'{i}.wav').exists() for i in range(1,17))
program="""import base64,json,hashlib
from pathlib import Path
p=Path('/workspace/mimi-hindi/m32')
d=p/'panel-stock32'/'text-STEP'
def emit(name,raw):
 print('BEGINX',name,hashlib.sha256(raw).hexdigest())
 print(base64.encodebytes(raw).decode())
 print('ENDX',name)
if (d/'render.json').is_file():
 done=(d/'results.json').is_file()
 rows=json.loads((d/'results.json').read_bytes())['records'] if done else json.loads((d/'render.json').read_bytes())
 assert len(rows)==16 and [x['id'] for x in rows]==json.loads((p/'panel16.json').read_bytes())
 import io,wave,collections
 if REFS:
  base=p.parent
  ver=json.loads((base/'dataset.json').read_bytes())['version']
  index=json.loads((base/'data'/ver/'index.json').read_bytes())['rows']
  starts=[];counts=collections.Counter()
  for name,_,_,_,_,samples,_ in index:
   starts.append(counts[name]);counts[name]+=samples
 clips=[]
 for n,r in enumerate(rows,1):
  f=d/(str(int(r['idx']))+'.wav')
  clips.append(dict(number=n,id=r['id'],speaker=r['speaker'],text=r['text'],cer=r['prediction']['cer'] if done else None))
  clips[-1]['originalCER']=r['original']['cer'] if done else None
  if REFS:
   idx=r['idx'];name,_,clip,_,_,samples,_=index[idx]
   assert clip==r['id'] and '/' not in name
   with (p/'pcm'/(name+'.pcm')).open('rb') as inp:
    inp.seek(2*starts[idx]);audio=inp.read(samples*2);assert len(audio)==samples*2
   buf=io.BytesIO()
   with wave.open(buf,'wb') as wav:
    wav.setparams((1,2,24000,0,'NONE','not compressed'));wav.writeframes(audio)
   emit('ref-'+str(n)+'.wav',buf.getvalue())
  if NEED:emit(str(n)+'.wav',f.read_bytes())
 emit('panel.json',json.dumps(dict(step=STEP,scored=done,clips=clips),allow_nan=False).encode())
""".replace('STEP',str(step)).replace('NEED',str(need)).replace('REFS',str(refs))
script="unset HISTFILE; set +o history; stty -echo\npython - <<'REVIEW'\n"+program+"\nREVIEW\nexit\n"
child=subprocess.run(cmd,input=script,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,timeout=185)
parts=None;got=set()
for line in child.stdout.splitlines():
 if line.startswith('BEGINX '):
  _,name,digest=line.split();parts=[]
 elif parts is not None and line.startswith('ENDX '):
  raw=base64.b64decode(''.join(parts),validate=True);parts=None
  assert hashlib.sha256(raw).hexdigest()==digest and line=='ENDX '+name
  if name=='panel.json':
   assert len(got)==16*(int(need)+int(refs))
   doc=json.loads(raw)
   assert doc['step']==step and len(doc['clips'])==16
  else:
   assert re.fullmatch(r'(?:ref-)?(?:[1-9]|1[0-6])\.wav',name)
   with wave.open(io.BytesIO(raw)) as f:
    assert f.getframerate()==24000 and f.getnchannels()==1 and f.getnframes()>0
   got.add(name)
  dest=original/name[4:] if name.startswith('ref-') else out/name
  tmp=dest.with_suffix('.part');tmp.write_bytes(raw);tmp.replace(dest)
 elif parts is not None:parts.append(line.strip())
if not meta.exists():sys.exit(2)
print(step,len(got),read(meta)['scored'])
