from pathlib import Path
import os,json,csv,hashlib,zipfile
import numpy as np
from compare_audio import tracks
root=Path(__file__).resolve().parent
os.umask(0o077)
def read(n):return json.loads((root/n).read_bytes())
def savecsv(name,rows):
 with (root/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0].keys())
  writer.writeheader();writer.writerows(rows)
stats=read('melody-catstats.json')['items']
labels=read('../large8/phone-targets.json')
cer=read('cat-cer-r4.json')
audio=[];paths=[]
for i,(label,r) in enumerate(zip(labels,read('view4.json'),strict=True),1):
 assert stats[i-1]['id']==label['id']==r['id']
 def path(k):return root.parent/f'large8/{i}-original.wav' if k=='original' else root/f'{i}-4-{k}.wav'
 a=tracks(path('original'),label['samples'])[0]
 for key in ['original','predicted-sampled','pitch-sampled']+[f'draw{k}' for k in range(1,6)]:
  file=path(key);paths.append((file,f"clip-{i}/{key}.wav"))
  b=tracks(file,label['samples'])[0]
  common=(a>0)&(b>0)
  x=12*np.log2(a[common]);y=12*np.log2(b[common])
  score=cer.get(file.name,{})
  if score:assert score['id']==r['id'] and score['sha']==hashlib.sha256(file.read_bytes()).hexdigest()
  audio.append(dict(id=r['id'],clip=i,variant=key,file=file.name,saved=file.stat().st_mtime_ns//1000000,
   correlation=round(float(np.corrcoef(x,y)[0,1]),5),spread=round(float(y.std()/x.std()),5),
   voiced_points=len(x),error_semitones=round(float(np.median(abs(x-y))),4),
   errors=score.get('errors'),chars=score.get('chars'),cer=score.get('cer'),text=r['text'],asr=score.get('text')))
assert len(audio)==32
savecsv('pitch-audio-r4.csv',audio)
tmp=root/'cat-audio-r4.tmp';tmp.write_text(json.dumps(audio,allow_nan=False,ensure_ascii=False));tmp.replace(root/'cat-audio-r4.json')
for name in ('original','predicted','pitch','draw'):
 group=[x for x in audio if x['variant'].startswith(name)]
 scored=[x for x in group if x['chars']]
 print(name,'r,spread,err, scored, CER',*[round(float(np.median([x[key] for x in group])),3) for key in ['correlation','spread','error_semitones']],len(scored),round(100*sum(x['errors'] for x in scored)/max(1,sum(x['chars'] for x in scored)),2))
with zipfile.ZipFile(root/'Draw-5-R4.zip','w',zipfile.ZIP_DEFLATED) as z:
 for file,tag in paths:
  if 'draw5.wav' in tag:z.write(file,tag.replace('/','-'))
with zipfile.ZipFile(root/'Draw-5-R4.zip') as z:
 assert z.testzip() is None and len(z.namelist())==4
if all(v['chars'] for v in audio):
 dest=root/'Pitch-samples-R4.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for file,tag in paths:z.write(file,tag)
  for file in ('pitch-audio-r4.csv',):z.write(root/file,file)
  z.writestr('README.txt','Mimi 8, round 4 EMA, update 18,732. Same four prompts and five class sequences as the round 2 test. Each numbered draw uses the same pitch choices for voiced segments. The frozen round 4 model supplies energy and fallback values in unvoiced segments. Recorded timing and equivalent seeds for all four prompts. Predicted-sampled is the round 4 baseline and pitch-sampled uses recorded pitch. CER is estimated by local Hindi Whisper large-v3-turbo.')
 with zipfile.ZipFile(dest) as z:assert z.testzip() is None
 print(dest,dest.stat().st_size)
