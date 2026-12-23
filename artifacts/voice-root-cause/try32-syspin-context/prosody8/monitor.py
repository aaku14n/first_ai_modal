from control import run,folder
import hashlib,base64,zlib,time,json,os,sys,subprocess
os.umask(0o077)
p=folder;p.mkdir(exist_ok=True)
def save(path,data):
 t=path.with_suffix('.tmp')
 t.write_text(json.dumps(data,separators=(',',':'),ensure_ascii=False))
 t.replace(path)
milestones=range(2,11)
def check():
 have=[i for i in milestones if (p/f'view{i}.json').exists()]
 z=run("""import hashlib
os.chdir(d/'run')
def read(n):return json.loads(Path(n).read_bytes()) if Path(n).exists() else {}
lines=Path('train10.log').read_text().splitlines() if Path('train10.log').exists() else []
out=dict(state=read('status10.json'),**read('loss.json'))
out["data_meta"]=read("stage.json")
out["config"]=read("config.json")
if not out['state']:out['state']=dict(phase='Preparing',rd=1)
if any('Traceback' in l for l in lines):out['error']=lines[-6:]
for i in range(2,11):
 f=Path(f'round{i}.json')
 if f.exists() and i not in """+repr(have)+""":
  b=f.read_bytes()
  out.update(number=i,sha=hashlib.sha256(b).hexdigest(),data=base64.b64encode(zlib.compress(b)).decode())
  break
out['gpu']=float(subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits']).strip())
try:
 def util():
  val=int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
  return val/1e6,time.monotonic()
 a=util()
 quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()
 cores=min(len(os.sched_getaffinity(0)),int(quota)/int(period)) if quota!='max' else len(os.sched_getaffinity(0))
 time.sleep(.45)
 b=util()
 out['cpu']=min(100,round(100*(b[0]-a[0])/(b[1]-a[1])/cores,1))
except Exception:out['cpu']=None
send(out)
""")
 hist=p/'hardware.json'
 samples=json.loads(hist.read_bytes()) if hist.exists() else []
 save(hist,samples[-1199:]+[[time.time(),z.pop('cpu'),z.pop('gpu')]])
 if 'error' in z:
  print(z['error'],flush=True)
  save(p/'live.json',dict(state={'phase':'Interrupted'},data_meta=z['data_meta'],at=int(time.time()*1000),available=have,metrics=z.get('metrics',[])))
  raise SystemExit(1)
 data=z.pop('data',None)
 print(z['state'],[round(m['loss'],4) for m in z.get('metrics',[])],have,flush=True)
 z.update(available=have,at=int(time.time()*1000))
 batches=p/'batches.json'
 hist=json.loads(batches.read_bytes()) if batches.exists() else []
 if z['state'].get('phase')=='Training' and z['state'].get('loss') is not None:
  v=z['state'];sample=[v['update'],v['lr'],v['loss'],None]
  if not hist or hist[-1][0]<sample[0]:hist.append(sample);save(batches,hist)
 save(p/'live.json',z)
 if data:
  b=zlib.decompress(base64.b64decode(data))
  assert hashlib.sha256(b).hexdigest()==z['sha']
  rec=json.loads(b);i=z['number'];assert rec['rd']==i and rec['clips']==74918
  assert len(rec['samples'])==4
  (p/f'report{i}.json').write_bytes(b)
  subprocess.run([sys.executable,'-Bu',str(p/'decode.py'),str(i)],check=True)
  have.append(i);save(p/'live.json',z)
 return z['state'].get('phase')=='Cancelled' or z['state'].get('phase')=='Complete' and all(i in have for i in milestones if i<=z['state']['rd'] and (i%2==0 or i==z['state']['rd']))
tries=0
while True:
 try:
  if check():break
  tries=0
 except Exception as e:
  print(type(e).__name__,str(e)[:105],flush=True)
  tries+=1
  if tries>=5:time.sleep(25)
 time.sleep(9)
