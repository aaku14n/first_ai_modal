import os,sys,json,hashlib,io,time,zipfile,subprocess,re,pickle,math
from pathlib import Path
from urllib.request import urlopen
import numpy as np,torch
os.umask(0o077)
def update(phase,**extra):
 p=Path('stage.tmp');p.write_text(json.dumps(dict(phase=phase,**extra)));p.replace('stage.json')
def prepare():
 cfg=json.load(sys.stdin)
 assert torch.cuda.device_count()==1 and 'A40' in torch.cuda.get_device_name()
 update('Preparing reader')
 try:import pyarrow.parquet as pq
 except ImportError:
  subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--only-binary=:all:','pyarrow==20.0.0'],check=True)
  import pyarrow.parquet as pq
 a=Path('annotations.zip')
 if not a.exists():
  for attempt in range(3):
   try:
    h=hashlib.sha256()
    with urlopen(cfg['url'],timeout=70) as stream,Path('annotations.part').open('wb') as f:
     while chunk:=stream.read(4194304):
      f.write(chunk);h.update(chunk)
      if f.tell()%(32*1024*1024)==0:update('Downloading annotations',bytes=f.tell())
    assert h.hexdigest()==cfg['sha']
    Path('annotations.part').rename(a);break
   except Exception as e:
    if attempt==2:raise RuntimeError(type(e).__name__) from None
 else:
  with a.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==cfg['sha']
 batches={}
 with zipfile.ZipFile(a) as archive:
  idx=json.loads(archive.read('index.json'))['rows']
  for b in sorted({r[0] for r in idx}):
   pf=pq.ParquetFile(io.BytesIO(archive.read(b+'.parquet')))
   row=next(pf.iter_batches(batch_size=1,columns=['annotation'])).to_pylist()[0]
   an=json.loads(row['annotation'])
   batches[b]=[len(an.get('pitch_hz',[])),len(an.get('voicing',[])),an.get('pitch_hop'),len(an['phones'][0].get('thirds',[]))]
 Path('coverage.json').write_text(json.dumps(batches))
 update('Downloaded',batches=len(batches),with_pitch=sum(bool(v[0]) for v in batches.values()))
try:prepare()
except Exception as e:update('Error',error=type(e).__name__);raise
