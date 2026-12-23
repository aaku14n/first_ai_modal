from pathlib import Path
import numpy as np, soundfile as sf, torch,json,os,hashlib
from moshi.models import loaders
from moshi.utils.compile import no_cuda_graph
os.umask(0o077)
p=Path(__file__).resolve().parent
import sys
rd=int(sys.argv[1])

result=json.loads((p/'report4.json').read_bytes())['samples']
modelpath=Path('artifacts/mimi/tokenizer-e351c8d8-checkpoint125.safetensors')
assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==json.loads(Path('artifacts/rasa-three/bundle/pilot.json').read_bytes())['codec']['sha256']
torch.set_num_threads(3)
codec=loaders.get_mimi(str(modelpath),device='cpu',num_codebooks=8).eval().requires_grad_(False)
def save(name,codes,samples=None):
 a=np.array(codes,dtype=np.int64)
 assert a.ndim==2 and a.shape[1]==8 and a.max()<2048 and a.min()>=0
 with torch.inference_mode(),no_cuda_graph():
  audio=codec.decode(torch.tensor(a.T.copy())[None])[0,0].float().numpy()
 assert len(audio)==1920*len(a) and np.isfinite(audio).all() and audio.std()>1e-5
 if samples is not None:
  assert len(audio)-1920<samples<=len(audio)
  audio=audio[:samples]
 gain=min(.95/np.abs(audio).max(),.08/np.mean(audio**2)**.5)
 path=p/(name+'.wav')
 sf.write(path,audio*gain,24000,subtype='PCM_16')
 wave,sr=sf.read(path)
 assert sr==24000 and len(audio)==len(wave) and np.std(wave)>1e-5
 print(name,len(codes),round(wave.std(),4),flush=True)
import time

assert rd==5 and len(result)==4
items=[]
for i,r in enumerate(result,1):
 src=p/f'melody-r5-pair{i}.json'
 for _ in range(470):
  if src.is_file():break
  time.sleep(2)
 item=json.loads(src.read_bytes())
 assert (item['id'],item['num'],item['rd'],item['updates'],item['seed'])==(r['id'],i,5,23415,88005)
 versions=item['versions']
 assert set(versions)=={'draw5','predicted-sampled'}
 assert versions['draw5']!=versions['predicted-sampled']
 row={k:r[k] for k in ('id','num','speaker','text')}
 row['saved']={}
 for name,codes in versions.items():
  assert len(codes)==len(r['ref'])
  tag=f'{i}-5-{name}'
  save(tag,codes)
  row['saved'][name]=(p/f'{tag}.wav').stat().st_mtime_ns//1000000
 items.append(row)
 (p/f'pair5-{i}.ready').write_text('ok')
tmp=p/'pair5.tmp'
tmp.write_text(json.dumps(items,ensure_ascii=False))
tmp.replace(p/'pair5.json')
