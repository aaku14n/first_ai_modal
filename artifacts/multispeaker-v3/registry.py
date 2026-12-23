"""Load only into the verified private research schema. No DB connection detail is persisted."""
import json,hashlib,os,sys,time
from pathlib import Path
from dotenv import dotenv_values
from clip_registry.connect import connect_url
from psycopg.types.json import Jsonb
os.umask(0o077)
D=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_bytes())
tag=read(D/'host/host.json')['tag']
root=D/('production-'+tag);release='hindi-v3-'+tag
manifest=root/'manifest.json'
def session():
 db=connect_url(dotenv_values('../emotion_studio/.env')['EMOTION_CLIPS_DB'])
 if not db or db.execute("""select ssl, obj_description(to_regnamespace('syspin')::oid,'pg_namespace'),to_regclass('syspin.clip_stages') is not null from pg_stat_ssl where pid=pg_backend_pid()""").fetchone()!=(True,'SYSPIN TTS registry v1',True):raise RuntimeError('Unverified database')
 return db
def counts(db):
 indexed,annotated=db.execute('select count(*),count(annotation_state) from research.clip where release_id=%s',(release,)).fetchone()
 data=dict(verified=True,indexed=indexed,annotated=annotated,updated=int(time.time()))
 old=read(root/'registry.json') if (root/'registry.json').exists() else {}
 for key in ('review','prep','sample5','boundary'):
  if key in old:data[key]=old[key]
 tmp=root/'registry.tmp';tmp.write_text(json.dumps(data));tmp.replace(root/'registry.json')
 print('Verified registry rows',indexed,'annotations',annotated,flush=True)
def init(db):
 with db.transaction():
  db.execute("set local lock_timeout='4s'")
  if db.execute("select to_regnamespace('research')").fetchone()[0] is None:
   db.execute("create schema research")
   db.execute("comment on schema research is 'Voice Lab private Hindi annotations v3'")
   db.execute("revoke all on schema research from public")
  if db.execute("""select obj_description(to_regnamespace('research')::oid,'pg_namespace')""").fetchone()[0]!='Voice Lab private Hindi annotations v3':raise ValueError('unexpected existing schema')
  db.execute((D/'research.sql').read_text(),prepare=False)
  digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
  db.execute("INSERT INTO research.release VALUES (%s,%s,'processing',now()) ON CONFLICT DO NOTHING",(release,digest))
  assert db.execute("select manifest_sha from research.release where release_id=%s",(release,)).fetchone()==(digest,)
  rows=read(manifest)
  if not db.execute('select count(*) from research.clip where release_id=%s',(release,)).fetchone()[0]:
   with db.cursor().copy('COPY research.clip(release_id,clip_id,batch,speaker,gender_id,split,sample_count,canonical_hz,audio_sha,object_name,generation) FROM STDIN') as stream:
    for r in rows:
     stream.write_row((release,r['id'],r['batch'],r['speaker'],r['gender_id'],r['split'],r['samples'],24000,r['audio_sha'],r['name'],str(r['generation'])))
  assert db.execute('select count(*),count(distinct batch) from research.clip where release_id=%s',(release,)).fetchone()==(len(rows),46)
 counts(db)
if __name__=='__main__':
 with session() as db:init(db)
