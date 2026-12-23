import io,json,hashlib,zipfile,sys,os
from pathlib import Path
sys.path.append('artifacts/multispeaker-v3/registry-deps')
import pyarrow.parquet as pq
from .naming import object_key,folder
from r2client import client,bucket
cache=Path(os.environ['Z'])/'examples'
cache.mkdir(exist_ok=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def get(s,k):
 obj=s.get_object(Bucket=bucket,Key=k)
 with obj['Body'] as f:
  if obj['ContentLength']>120_000_000:raise ValueError('Size')
  b=f.read()
  assert hashlib.md5(b).hexdigest()==obj['ETag'].strip('"')
  return b
def examples(n):
 folder(n)
 dest=cache/(n+'.json')
 if dest.exists():return json.loads(dest.read_bytes())
 s=client();base='audio/hindi/'+n+'/sample/'
 rows=json.loads(get(s,base+'index.json'))
 assert [r['number'] for r in rows]==list(range(1,7))
 k=object_key(n,'annotations')
 local=cache.parent/'oldbundles'/'annotations'/(n[:10]+'.zip')
 with zipfile.ZipFile(local if ('-studio-' in n or '-syspin-' in n) and local.exists() else io.BytesIO(get(s,k))) as z:
  b=z.read('part-0001.parquet')
  assert digest(b)==json.loads(z.read('metadata.json'))['sha256']
  t=pq.read_table(io.BytesIO(b),columns=['id','speaker','audio_sha','audio_hz','samples','annotation','map_mimi','map_encodec'],page_checksum_verification=True,use_threads=False)
  import pyarrow.compute as pc,pyarrow as pa
  sub=t.filter(pc.is_in(t['id'],value_set=pa.array([r['id'] for r in rows])))
  table={r['id']:r for r in sub.to_pylist()}
 assert len(table)==len(rows)
 for row in rows:
  r=table[row['id']]
  assert r['audio_sha']==row['source_sha256'] and r['speaker']==row['speaker'] and r['audio_hz']==24000
  ann=json.loads(r['annotation'])
  assert ann.get('mfa_sha') and ann['words'] and ann['phones']
  row.update(samples=r['samples'],annotation=ann,archive=k,mimi_map=len(r['map_mimi'])//12,encodec_map=len(r['map_encodec'])//12)
 tmp=dest.with_suffix('.'+os.urandom(6).hex()+'.tmp')
 tmp.write_text(json.dumps(rows,ensure_ascii=False));tmp.replace(dest)
 return rows
if __name__=='__main__':
 for n in sys.argv[1:]:
  rows=examples(n);a=rows[0]['annotation']
  print(n,[(len(r['annotation']['words']),len(r['annotation']['phones']),r['samples']) for r in rows],flush=True)
  print(list(a),str(a['words'][0])[:180],str(a['phones'][0])[:200],flush=True)

def approved(speaker,snapshot):
 from .database import connection
 relevant={g[0] for g in snapshot['groups'] if g[3]==speaker}
 if not relevant:return []
 indexes=sorted(n for n in relevant if snapshot['storage'].get(n,{}).get('samples')==6)
 if indexes and not any((cache/(n+'.json')).exists() for n in indexes):examples(indexes[0])
 found=[]
 for n in indexes:
  if not (cache/(n+'.json')).is_file():continue
  found.extend((n,r) for r in examples(n) if r['speaker']==speaker)
 if not found:return []
 with connection() as db:
  check={(k,i):(h,t) for k,i,h,t in db.execute("""select batch_key,clip_id,pcm_file_sha,style from research.training_eligible_v1
    where speaker_key=%s and clip_id=any(%s)""",(speaker,[r['id'] for _,r in found]))}
 results=[]
 for n,r in found:
  if (n,r['id']) not in check:continue
  h,style=check[(n,r['id'])]
  if h!=r['source_sha256']:continue
  a=r['annotation']
  if not all(0<=x['start']<x['end']<=r['samples'] for x in a['words']+a['phones']):continue
  results.append(dict(batch=n,number=r['number'],text=r['text'],id=r['id'],samples=r['samples'],style=style,words=len(a['words']),phones=len(a['phones'])))
 return results
