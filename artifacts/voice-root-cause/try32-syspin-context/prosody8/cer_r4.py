import os,json,sys,time,hashlib
from pathlib import Path
from streaming_tts.monitoring import normalized,distance
from faster_whisper import WhisperModel
p=Path(__file__).resolve().parent
os.umask(0o077)
w=next(Path.home().glob('.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/*'))
m=WhisperModel(str(w),device='cpu',compute_type='int8',cpu_threads=5,local_files_only=True)
rows=json.loads((p/'view4.json').read_bytes())
output=p/'cat-cer-r4.json'
data=json.loads(output.read_bytes()) if output.exists() else {k:v for k,v in json.loads((p/'cat-cer.json').read_bytes()).items() if k.endswith('-original.wav')}
for name in sys.argv[1:]:
 for i,row in enumerate(rows,1):
  f=(p.parent/'large8'/f'{i}-original.wav' if name=='original' else p/f'{i}-4-{name}.wav')
  for _ in range(160):
   if f.is_file() and (not name.startswith('draw') or (p/(name+'-r4.ready')).exists()):break
   time.sleep(2)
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
