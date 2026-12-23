import os,sys,json,hashlib,io,time,zipfile,subprocess,re,pickle,math
from pathlib import Path
from urllib.request import urlopen
sys.path.insert(0,'../lib')
import numpy as np,torch
from features import prosody,accumulate,normalize
os.umask(0o077)
def update(phase,**extra):
 p=Path('stage.tmp');p.write_text(json.dumps(dict(phase=phase,**extra)));p.replace('stage.json')
def prepare():
 import pyarrow.parquet as pq
 a=Path('annotations.zip')
 rows=[];seen=set()
 with zipfile.ZipFile(a) as archive:
  ix=json.loads(archive.read('index.json'))['rows'];spl=json.loads(archive.read('suggested_split.json'))
  want={r[2]:(r[0],r[5],s) for r,s in zip(ix,spl,strict=True) }
  assert len(want)==75649
  speak={r[2]:r[3] for r in ix}
  speakers=sorted(set(speak.values()))
  speaker_id={s:i for i,s in enumerate(speakers)}
  stats=np.zeros((len(speakers),2,3))
  for b in sorted(set(r[0] for r in want.values())):
   pf=pq.ParquetFile(io.BytesIO(archive.read(b+'.parquet')))
   for batch in pf.iter_batches(batch_size=128,use_threads=False,columns=['id','speaker','samples','text_train','annotation','codes_mimi_32','mimi_32_hash']):
    for r in batch.to_pylist():
     k=r['id']
     if k not in want:continue
     n=r['samples'];buf=r['codes_mimi_32']
     assert k not in seen and r['speaker']==speak[k] and (b,n)==want[k][:2] and hashlib.sha256(buf).hexdigest()==r['mimi_32_hash']
     codes=np.frombuffer(buf,'<u2').reshape(-1,32)[:,:8].astype(np.int16,copy=True)
     assert codes.shape==((n+1919)//1920,8) and 0<=codes.min()<=codes.max()<2048
     ann=json.loads(r['annotation']);phones=ann['phones'];words=ann['words']
     tokens=[None];dur=[phones[0]['start']];confidence=[1.]
     dm=set(ann['duration_mask'])
     for w,word in enumerate(words):
      for i in range(word['first_phone'],word['first_phone']+word['count']):
       p=phones[i];assert p['word']==w
       tokens.append(p['symbol']);dur.append(p['duration']);confidence.append(0. if i in dm else 1.)
      end=words[w+1]['start'] if w+1<len(words) else n
      tokens.append(None);dur.append(end-word['end']);confidence.append(float(not any(l<end and h>word['end'] for l,h in ann.get('pause_mask_samples',[]))))
     assert sum(dur)==n and min(dur)>=0
     feat=prosody(ann)
     if want[k][2]=='train':accumulate(stats,speaker_id[speak[k]],feat)
     z=np.full((len(tokens),6),np.nan,dtype=np.float32)
     z[[j for j,tok in enumerate(tokens) if tok is not None]]=feat
     rows.append((k,r['text_train'],want[k][2],tokens,dur,confidence,codes,z))
     seen.add(k)
   update('Packing 8 codebooks',count=len(rows))
 assert seen==set(want)
 train=[r for r in rows if r[2]=='train'];val=[r for r in rows if r[2]=='validation']
 assert len(train)==74918 and len(val)==731
 vocab={s:i+3 for i,s in enumerate(sorted({v for r in train for v in r[3] if v is not None}))}
 import collections
 norm=lambda txt:''.join(txt.split())
 seen_text={norm(r[1]) for r in train}
 cnt=collections.Counter(norm(r[1]) for r in val)
 available=collections.Counter(speak[r[0]] for r in train)
 test=[];chosen=set()
 for row in sorted(val,key=lambda r:(-available[speak[r[0]]],abs(len(r[6])-90),r[0])):
  if norm(row[1]) in seen_text or cnt[norm(row[1])]!=1 or speak[row[0]] in chosen or not available[speak[row[0]]]:continue
  if all(v is None or v in vocab for v in row[3]):
   test.append(row[0]);chosen.add(speak[row[0]])
  if len(test)==4:break
 assert len(test)==4 and np.isfinite(stats).all() and (stats[:,:,0].sum(0)>0).all()
 np.save('train_stats.npy',stats)
 assert [r[0] for r in rows if r[0] in test]==['HIN_F_NEWS_00177', 'HIN_M_BOOK_01014', 'IISc_SYSPINProject_hi_f_GENE_02148', 'IISc_SYSPINProject_hi_m_AGRI_00330']
 data=[(k,txt,'test' if k in test else fold,[1 if x is None else vocab.get(x,2) for x in toks],ds,qs,a,speaker_id[speak[k]],normalize(z,speaker_id[speak[k]],stats)) for k,txt,fold,toks,ds,qs,a,z in rows]
 with open('data.tmp','wb') as f:pickle.dump((data,vocab,speakers),f)
 Path('data.tmp').rename('data.pkl')
 update('Ready',pitch_targets=int(stats[:,0,0].sum()),energy_targets=int(stats[:,1,0].sum()),count=len(rows),training=len(train),speakers=len(speakers),train_hours=sum(sum(r[4]) for r in train)/86400000,frames=sum(len(r[6]) for r in train),max_frames=max(len(r[6]) for r in train),test=[len(r[6]) for r in val if r[0] in test],vocab=len(vocab))
if __name__=='__main__':
 try:prepare()
 except Exception as ex:update('Error',error=type(ex).__name__);raise
