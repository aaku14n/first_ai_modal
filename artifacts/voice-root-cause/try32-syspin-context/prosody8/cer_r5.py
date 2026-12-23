import os,json,sys,time,hashlib
from pathlib import Path
from streaming_tts.monitoring import normalized,distance
from faster_whisper import WhisperModel
p=Path(__file__).resolve().parent
os.umask(0o077)
w=next(Path.home().glob('.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*'))
m=WhisperModel(str(w),device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
rows=json.loads((p/'view4.json').read_bytes())
output=p/'pair5-cer.json'
data=json.loads(output.read_bytes()) if output.exists() else {}
for i,row in enumerate(rows,1):
 for _ in range(500):
  if (p/f'pair5-{i}.ready').exists():break
  time.sleep(2)
 for name in ('predicted-sampled','draw5'):
  f=p/f'{i}-5-{name}.wav'
  assert f.is_file()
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
