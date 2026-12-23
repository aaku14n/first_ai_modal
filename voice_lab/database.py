from pathlib import Path
import sys,json,collections,hashlib
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home/'vendor'))
from registry import session,release
from paths import label,batches
def connection():
 db=session()
 with db.transaction():
  assert db.execute("select obj_description(to_regnamespace('research')::oid,'pg_namespace')").fetchone()==('Voice Lab private Hindi annotations v3',)
 return db
def install():
 items=json.loads((home/'catalog_counts.json').read_bytes())
 assert len(items)>0 and sum(r[-2] for r in items)==52031
 with connection() as db,db.transaction():
  db.execute("set local lock_timeout='4s'")
  db.execute("""CREATE TABLE IF NOT EXISTS research.audio_groups (
    batch_key text NOT NULL, dataset text NOT NULL, language text NOT NULL,
    speaker_key text NOT NULL, gender text NOT NULL, style text NOT NULL, split text NOT NULL,
    clips integer NOT NULL CHECK(clips>0), samples bigint NOT NULL CHECK(samples>0),
    PRIMARY KEY(batch_key,dataset,language,speaker_key,gender,style,split));
    CREATE TABLE IF NOT EXISTS research.audio_storage(
    batch_key text PRIMARY KEY, assets jsonb NOT NULL, observed_at timestamptz NOT NULL);
    CREATE TABLE IF NOT EXISTS research.audio_jobs(
    job text PRIMARY KEY, status jsonb NOT NULL, observed_at timestamptz NOT NULL);
    REVOKE ALL ON research.audio_groups,research.audio_storage,research.audio_jobs FROM PUBLIC;
    CREATE TEMP TABLE staged (LIKE research.audio_groups) ON COMMIT DROP""",prepare=False)
  rows=db.execute("""SELECT batch,coalesce(speaker,''),gender_id,split,count(*),sum(sample_count) FROM research.clip
    WHERE release_id=%s GROUP BY 1,2,3,4""",(release,)).fetchall()
  assert sum(r[4] for r in rows)==36373
  with db.cursor().copy('COPY staged FROM STDIN') as c:
   for i,s,g,split,count,n in rows:
    prefix=label(i)
    c.write_row((prefix+'-batch-%04d'%i,'SYSPIN' if prefix.startswith('syspin') else 'Studio','Hindi',s,{1:'Female',2:'Male'}.get(g,'Unknown'),'Unlabeled',split,count,n))
   for i,s,style,g,count,n in items:
    rasa=s.startswith('rasa_hi_')
    prefix='rasa-'+g.lower() if rasa else 'indicvoices-r-mixed'
    c.write_row((prefix+'-batch-%04d'%i,'Rasa' if rasa else 'IndicVoices-R','Hindi',s,g,style,'train',count,n))
  assert db.execute("select count(*) from staged t left join research.speaker_source s using(speaker_key) where t.speaker_key<>'' and s.speaker_uuid is null").fetchone()[0]==0
  db.execute("""UPDATE research.speaker_source s SET gender=t.gender FROM (select speaker_key,min(gender) gender from staged where speaker_key<>'' group by 1 having count(distinct gender)=1) t WHERE t.speaker_key=s.speaker_key AND s.gender is null""")
  db.execute("""INSERT INTO research.audio_groups SELECT * FROM staged ON CONFLICT(batch_key,dataset,language,speaker_key,gender,style,split) DO UPDATE SET clips=excluded.clips,samples=excluded.samples""")
  counts=db.execute("""select count(distinct batch_key),count(distinct nullif(speaker_key,'')),sum(clips),round(sum(samples)/86400000.0,3) from research.audio_groups""").fetchone()
  print(counts)
  assert tuple(counts[:3])==(65,378,88404)
if __name__=='__main__':install()
