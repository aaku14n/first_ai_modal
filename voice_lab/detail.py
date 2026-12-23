import re,json
from r2client import client,bucket
def respond(handler,url,snapshot):
 voice=re.fullmatch(r'/api/speaker/([A-Za-z0-9_-]{1,100})',url)
 if voice:
  from .examples import approved
  handler.reply(json.dumps(approved(voice[1],snapshot),ensure_ascii=False).encode(),'application/json')
  return True
 annotation=re.fullmatch(r'/api/sample/(batch-[0-9]{4}-[a-z0-9-]+)/0([1-6])\.json',url)
 if annotation and snapshot['storage'].get(annotation[1],{}).get('samples')==6:
  from .examples import examples
  r=examples(annotation[1])[int(annotation[2])-1]
  handler.reply(json.dumps(r,ensure_ascii=False,allow_nan=False).encode(),'application/json')
  return True
 run=re.fullmatch(r'/api/run/([a-f0-9]{24})',url)
 if run:
  from .database import connection
  with connection() as db:
   row=db.execute('select points from research.lab_runs where run_id=%s',(run[1],)).fetchone()
  if not row:return False
  handler.reply(json.dumps(row[0],allow_nan=False).encode(),'application/json')
  return True
 m=re.fullmatch(r'/api/sample/(batch-[0-9]{4}-[a-z0-9-]+)/(index\.json|0[1-6]\.wav)',url)
 if not m or snapshot['storage'].get(m[1],{}).get('samples')!=6:return False
 obj=client().get_object(Bucket=bucket,Key='audio/hindi/'+m[1]+'/sample/'+m[2])
 with obj['Body'] as stream:
  if obj['ContentLength']>15_000_000:raise ValueError('Size')
  data=stream.read()
 if m[2]=='index.json':
  rows=json.loads(data)
  if len(rows)!=6 or [r['number'] for r in rows]!=list(range(1,7)):raise ValueError('Sample count')
  data=json.dumps([{k:r[k] for k in ['number','speaker','text']} for r in rows]).encode()
  media='application/json'
 else:
  if data[:4]!=b'RIFF' or data[8:12]!=b'WAVE':raise ValueError('Audio')
  from .examples import examples,digest
  record=examples(m[1])[int(m[2][:2])-1]
  if digest(data)!=record['wav_sha256']:raise ValueError('Sample integrity')
  media='audio/wav'
 handler.reply(data,media)
 return True
