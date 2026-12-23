import sys,io,zipfile,collections,os,re
sys.path.insert(0,'../lib')
import torch as t
import pyarrow.parquet as pq
from pathlib import Path
import time
while not Path('cat-train.pt').exists():time.sleep(2)
info={}
with zipfile.ZipFile('annotations.zip') as z:
 for name in z.namelist():
  if not name.endswith('.parquet'):continue
  for row in pq.ParquetFile(io.BytesIO(z.read(name))).read(columns=['id','style']).to_pylist():
   key=row['id'];style=row['style'] or 'Unlabeled'
   isivr=bool('ivr' in str(style).lower() or re.search(r'(^|[_-])ivr([_-]|$)',key,re.I))
   if 'extempore' in str(style).lower():style='Extempore'
   elif isivr:style='IVR'
   info[key]=style
out={}
for part in ('train','val','test'):
 _,buf=t.load(f'cat-{part}.pt',weights_only=True,mmap=True)
 names=[info[k] for k in buf[0]]
 if part=='train':
  counts=collections.Counter(names)
  print(counts,flush=True)
  labels={s:i+1 for i,s in enumerate(sorted(k for k,c in counts.items() if c>=20 or k in ('IVR','Extempore')))}
  assert labels['IVR']!=labels['Extempore']
 out[part]=t.tensor([labels.get(s,0) for s in names])
t.save((labels,out),'cat-styles.tmp')
os.replace('cat-styles.tmp','cat-styles.pt')
print('Labels ready',flush=True)
