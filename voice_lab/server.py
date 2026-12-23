import os,json,re,sys,time,threading,traceback,subprocess,hashlib,io
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from .database import connection
from .naming import folder,object_key
from psycopg.types.json import Jsonb
from r2client import client,bucket
from paths import batches
base=Path(__file__).resolve().parent
workspace=Path(os.environ['Z'])
port=8846
snapshot={};lastgood=0
def update():
 global snapshot,lastgood
 with connection() as db:
  while True:
   with db.transaction():
    db.execute('set transaction read only')
    rows=db.execute("""select g.batch_key,dataset,language,g.speaker_key,g.gender,style,split,clips,samples,coalesce(s.source_speaker,'') from research.audio_groups g left join research.speaker_source s using(speaker_key) order by dataset,g.batch_key,g.speaker_key""").fetchall()
    storage=db.execute('select batch_key,assets,extract(epoch from observed_at)::float from research.audio_storage').fetchall()
    jobs=db.execute('select job,status from research.audio_jobs').fetchall()
    runs=[]
    if db.execute("select to_regclass('research.lab_runs') is not null").fetchone()[0]:
     runs=[r[0] for r in db.execute('select summary from research.lab_runs order by updated desc').fetchall()]
   snapshot=dict(groups=[[folder(r[0]),*r[1:]] for r in rows],storage={k:v for k,v,t in storage},storage_time=max([t for _,_,t in storage] or [0]),jobs=dict(jobs),runs=runs,at=time.time())
   lastgood=time.time()
   time.sleep(8)
def guarded(fn,delay):
 while True:
  try:fn()
  except Exception as exc:print(fn.__name__,type(exc).__name__,traceback.extract_tb(exc.__traceback__)[-1].lineno,flush=True)
  time.sleep(delay)
def sync():
 r=client()
 objs={x['Key']:x for page in r.get_paginator('list_objects_v2').paginate(Bucket=bucket,Prefix='audio/hindi/') for x in page.get('Contents',[]) if x['Size']}
 values=[]
 for name,*_ in batches():
  n=folder(name)
  v={k:objs[object_key(n,k)]['Size'] for k in ('audio','transcripts','annotations','mimi-8','encodec-12k') if object_key(n,k) in objs}
  sample='audio/hindi/'+n+'/sample/'
  if sample+'index.json' in objs and all(sample+'%02d.%s'%(i,e) in objs for i in range(1,7) for e in ['wav','txt']):v['samples']=6
  values.append((n,Jsonb(v)))
 with connection() as db,db.transaction():
  with db.cursor() as c:c.executemany("""insert into research.audio_storage values(%s,%s,now()) on conflict(batch_key) do update set assets=excluded.assets, observed_at=excluded.observed_at""",values)
def gpu():
 subprocess.run([sys.executable,str(workspace/'viewstatus.py')],check=True,timeout=52,capture_output=True)
 p=json.loads((workspace/'pipeline.json').read_bytes());p.pop('logs',None)
 with connection() as db,db.transaction():
  db.execute("""insert into research.audio_jobs values ('prepare',%s,now()) on conflict(job) do update set status=excluded.status,observed_at=excluded.observed_at""",(Jsonb(p),))
def sync_listening():
 feed=workspace/'m32-live.json'
 if not feed.exists():return
 live=json.loads(feed.read_bytes())
 scored={s['step'] for s in live['scores']}
 for step,_ in reversed(live['validations']):
  if step not in live['evaluation_steps']:continue
  folder=workspace/'m32-samples'/str(step)
  panel=folder/'panel.json'
  if panel.exists() and (step not in scored or json.loads(panel.read_bytes())['scored']):continue
  subprocess.run([sys.executable,str(workspace/'m32_listen_sync.py'),str(step)],timeout=215,check=True,stdin=subprocess.DEVNULL)
  return

class Web(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def do_GET(self):
  if self.headers.get('Host') not in ('127.0.0.1:'+str(port),'localhost:'+str(port)) or self.headers.get('Sec-Fetch-Site')=='cross-site' and self.path!='/':return self.send_error(403)
  url=self.path.split('?')[0]
  try:
   if url.startswith('/api/syspin-') or url in ('/api/run/syspin-mimi8-prosody','/api/run/syspin-mimi8-large','/api/run/syspin-mimi8-pause','/api/run/syspin-mimi8-scheduled','/api/run/syspin-mimi8-full','/api/run/syspin-dac8-rerun','/api/run/syspin-dac8','/api/run/syspin-mimi8','/api/run/syspin-mimi8-nohistory','/api/run/syspin-mimi8-depth'):
    from .syspin import respond as syspin_response
    return syspin_response(self,url)
   if url=='/api/mimi32/listen':
    return self.reply((workspace/'mimi32-listen/index.json').read_bytes(),'application/json')
   if re.fullmatch(r'/api/mimi32/listen/[1-5]-(?:original|8|16|32)\.wav',url):
    return self.reply((workspace/'mimi32-listen'/Path(url).name).read_bytes(),'audio/wav')
   clip=re.fullmatch(r'/api/m32-samples/(original|[1-9][0-9]{3,4})/([1-9]|1[0-6])\.wav',url)
   if clip:
    file=workspace/'m32-samples'/clip[1]/(clip[2]+'.wav')
    if not file.is_file():return self.send_error(404)
    return self.reply(file.read_bytes(),'audio/wav')
   if url=='/api/m32-training':
    f=workspace/'m32-live.json'
    if not f.is_file():return self.reply(b'null','application/json')
    d=json.loads(f.read_bytes())
    d['panels']=[]
    for n in reversed(d.get('evaluation_steps',[])):
     panel=workspace/'m32-samples'/str(n)/'panel.json'
     if panel.is_file():
      data=json.loads(panel.read_bytes())
      data['round']=d['evaluation_steps'].index(n)+1
      d['panels'].append(data)
    d['cer']=[]
    for item in sorted(workspace.glob('m32-cer-*.json')):
     result=json.loads(item.read_bytes())
     if result.get('count')==16:d['cer'].append([int(result['step']),float(result['cer'])])
    return self.reply(json.dumps(d,allow_nan=False).encode(),'application/json')
   if url=='/api/mimi32':
    file=workspace/'mimi32-progress.json'
    if not file.exists():return self.reply(b'null','application/json')
    p=json.loads(file.read_bytes())
    release=json.loads((workspace/'mimi-release.json').read_bytes())
    p.update(hours=release['hours'],totalBatches=65)
    public={k:p.get(k) for k in ('phase','clips','total','seconds','hours','totalBatches','batches','elapsed','observed','prepared','gpu','batch','at')}
    return self.reply(json.dumps(public,allow_nan=False).encode(),'application/json')
   if url=='/api/training-hours':
    from .run_hours import report
    return self.reply(json.dumps(report(workspace)).encode(),'application/json')
   if url in ('/api/qwen01','/api/encodec01'):
    root=workspace/url.split('/')[-1]
    records={m:json.loads((root/m/'results.json').read_bytes()) for m in (['final','first','balanced'] if url=='/api/qwen01' else ['final','first']) if (root/m/'results.json').exists()}
    return self.reply(json.dumps(records).encode(),'application/json')
   if re.fullmatch(r'/api/(?:qwen01|encodec01)/(first|final)/(generated|reconstruction)-[12]\.wav',url) or re.fullmatch(r'/api/qwen01/balanced/(generated|reconstruction)-(?:[1-9]|10)\.wav',url):
    return self.reply((workspace/url.removeprefix('/api/')).read_bytes(),'audio/wav')
   if url=='/api/data':
    if not lastgood:return self.send_error(503)
    from .syspin import feed
    current=snapshot
    runs=[]
    for key in ['syspin-mimi8-prosody','syspin-mimi8-large','syspin-mimi8-pause','syspin-mimi8-scheduled','syspin-mimi8-full','syspin-dac8-rerun','syspin-dac8','syspin-mimi8-depth','syspin-mimi8-nohistory','syspin-mimi8']:
     try:local=feed(key)
     except (OSError,ValueError,KeyError):local=None
     if local:runs.append(local['summary'])
    if runs:current=dict(current,runs=[*runs,*current['runs']])
    return self.reply(json.dumps(current,allow_nan=False).encode(),'application/json')
   if url in ['/','/app.js','/style.css','/listen.js','/acoustics.js']:
    return self.reply((base/'static'/('index.html' if url=='/' else url[1:])).read_bytes(),{'/':'text/html; charset=utf-8','/app.js':'text/javascript','/listen.js':'text/javascript','/acoustics.js':'text/javascript','/style.css':'text/css'}[url])
   from .detail import respond
   if respond(self,url,snapshot):return
   self.send_error(404)
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception as exc:
   print('request',type(exc).__name__,flush=True);self.send_error(503)
 def reply(self,data,kind):
  self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.send_header('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; frame-ancestors 'none'");self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',port),Web)
 for fn,d in [(update,4),(sync,50),(gpu,60),(sync_listening,25)]:threading.Thread(target=guarded,args=(fn,d),daemon=True).start()
 server.serve_forever()
