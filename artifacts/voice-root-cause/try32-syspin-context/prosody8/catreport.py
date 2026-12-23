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
older=read('melody-rich.json')
labels=read('../large8/phone-targets.json')
cer=read('cat-cer.json')
mel=[];audio=[];paths=[]
for i,(row,old) in enumerate(zip(stats,older,strict=True),1):
 assert row['id']==old['id']
 for s in row['samples']:
  mel.append(dict(clip=i,id=row['id'],split='test' if i<=4 else 'validation',baseline_r=row['baseline']['corr'],baseline_ratio=row['baseline']['ratio'],context_r=old['corr'],context_ratio=old['ratio'],**{k:v for k,v in s.items() if k!='classes'}))
savecsv('pitch-draws.csv',mel)
for i,(label,r) in enumerate(zip(labels,read('view2.json'),strict=True),1):
 assert stats[i-1]['id']==label['id']==r['id']
 def path(k):return root.parent/f'large8/{i}-original.wav' if k=='original' else root/f'{i}-2-{k}.wav'
 a=tracks(path('original'),label['samples'])[0]
 for key in ['original','predicted-sampled','xcontext','pitch-sampled']+[f'draw{k}' for k in range(1,6)]:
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
assert len(audio)==36 and len(mel)==100
savecsv('pitch-audio.csv',audio)
tmp=root/'cat-audio.tmp';tmp.write_text(json.dumps(audio,allow_nan=False,ensure_ascii=False));tmp.replace(root/'cat-audio.json')
for name in ('original','predicted','xcontext','pitch','draw'):
 group=[x for x in audio if x['variant'].startswith(name)]
 scored=[x for x in group if x['chars']]
 print(name,'r,spread,err, scored, CER',*[round(float(np.median([x[key] for x in group])),3) for key in ['correlation','spread','error_semitones']],len(scored),round(100*sum(x['errors'] for x in scored)/max(1,sum(x['chars'] for x in scored)),2))
if all(v['chars'] for v in audio):
 dest=root/'Pitch-samples-R2.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
  for file,tag in paths:z.write(file,tag)
  for file in ('pitch-draws.csv','pitch-audio.csv'):z.write(root/file,file)
  z.writestr('README.txt','Mimi 8, frozen round 2, four test sentences. Predicted-sampled is the MSE baseline. Xcontext adds metadata. Pitch-sampled uses recorded pitch. Draw1 to draw5 sample a separate 65-class predictor. Timing is recorded. Energy is predicted. The speaker and audio random seeds are fixed per prompt.\n\nPitch-draws.csv contains 20 sentences with five draws each. Corr and ratio use mutually voiced phoneme thirds. Used_r and used_ratio include the frozen fallback on predicted unvoiced thirds, measured across all reference-voiced thirds, like the baseline. The ratio is standard deviation in log pitch divided by recorded standard deviation.\n\nPitch-audio.csv contains decoded measurements at mutually voiced 10 ms points. CER uses local Hindi Whisper large-v3-turbo and normalizes punctuation and whitespace. A reference-selected best draw is an analysis only, unavailable at inference.\n')
 with zipfile.ZipFile(dest) as z: assert z.testzip() is None
 print(dest,dest.stat().st_size)
