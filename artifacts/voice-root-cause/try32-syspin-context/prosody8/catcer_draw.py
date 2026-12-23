import os,json,sys,time,hashlib
from pathlib import Path
from streaming_tts.monitoring import normalized,distance
from faster_whisper import WhisperModel
p=Path(__file__).resolve().parent
os.umask(0o077)
w=next(Path.home().glob('.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*'))
m=WhisperModel(str(w),device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
rows=json.loads((p/'view2.json').read_bytes())
output=p/'cat-cer.json'
data=json.loads(output.read_bytes()) if output.exists() else {}
for i,row in enumerate(rows,1):
 for name in sys.argv[1:]:
  for _ in range(120):
   if (p/f"draw{i}.ready").exists():break
   time.sleep(2)
  f=(p.parent/'large8'/f'{i}-original.wav' if name=='original' else p/f'{i}-2-{name}.wav')
  if not f.exists():continue
  digest=hashlib.sha256(f.read_bytes()).hexdigest()
  if data.get(f.name,{}).get('sha')==digest:continue
  seg,_=m.transcribe(str(f),language='hi',beam_size=3,condition_on_previous_text=False,vad_filter=False,temperature=0)
  tr=' '.join(s.text.strip() for s in seg)
  ref=normalized(row['text']).replace(' ','')
  hyp=normalized(tr).replace(' ','')
  e=distance(ref,hyp)
  data[f.name]=dict(id=row['id'],sha=digest,text=tr,errors=e,chars=len(ref),cer=100*e/len(ref))
  tmp=output.with_suffix('.tmp')
  tmp.write_text(json.dumps(data,ensure_ascii=False));tmp.replace(output)
  print(f.name,e,len(ref),flush=True)
