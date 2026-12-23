import os,json,zipfile,hashlib,csv,time
import soundfile as sf
from pathlib import Path
p=Path(__file__).resolve().parent
os.umask(0o077)
read=lambda name:json.loads((p/name).read_bytes())
prompts=read('view4.json')
rows=read('pair5.json')
cer=read('pair5-cer.json')
assert len(cer)==8 and len(rows)==4
stats=[]; files=[]
for i,(a,b) in enumerate(zip(prompts,rows,strict=True),1):
 assert a['id']==b['id'] and a['text']==b['text'] and a['num']==i
 entry=read(f'melody-r5-pair{i}.json')
 assert entry['updates']==23415 and entry['rd']==5 and entry['id']==a['id']
 assert set(entry['versions'])=={'predicted-sampled','draw5'}
 for k,title in [('predicted-sampled','Default'),('draw5','Melody-5')]:
  f=p/f'{i}-5-{k}.wav'
  meta=sf.info(f)
  assert meta.samplerate==24000 and meta.channels==1 and meta.frames==1920*len(a['ref'])
  m=cer[f.name]
  assert m['id']==a['id'] and m['sha']==hashlib.sha256(f.read_bytes()).hexdigest()
  files.append((f,f'Clip-{i}/{title}.wav'))
  stats.append(dict(clip=i,id=a['id'],version=title,cer_pct=round(m['cer'],2),errors=m['errors'],characters=m['chars'],transcript=a['text'],recognized=m['text']))
assert len(set(x['sha'] for x in cer.values()))==8 and len(list(p.glob('[1-4]-5-*.wav')))==8
for k in ('Default','Melody-5'):
 group=[r for r in stats if r['version']==k]
 print(k,round(100*sum(r['errors'] for r in group)/sum(r['characters'] for r in group),2),[r['cer_pct'] for r in group])
with (p/'round5-cer.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(stats[0]))
 w.writeheader();w.writerows(stats)
dest=p/'Round-5-Default-and-Melody-5.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
 for f,path in files:z.write(f,path)
 z.write(p/'round5-cer.csv','round5-cer.csv')
with zipfile.ZipFile(dest) as z:assert len(z.namelist())==9 and z.testzip() is None
print(dest)
