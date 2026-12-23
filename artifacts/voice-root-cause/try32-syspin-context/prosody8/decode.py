from pathlib import Path
import numpy as np, soundfile as sf, torch,json,os,hashlib
from moshi.models import loaders
from moshi.utils.compile import no_cuda_graph
os.umask(0o077)
p=Path(__file__).resolve().parent
import sys
rd=int(sys.argv[1])

result=json.loads((p/f'report{rd}.json').read_bytes())['samples']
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
sources=json.loads((p.parent/'large8'/'view7.json').read_bytes())
assert len(result)==len(sources)==4
expected={a+'-'+b for a in ['predicted','pitch','energy','both'] for b in ['sampled','greedy']}
for r,ref in zip(result,sources,strict=True):
 assert [r[k] for k in ('num','id','text','ref')]==[ref[k] for k in ('num','id','text','ref')]
 assert set(r['runs'])==expected
 r['saved']={}
 for name,record in r['runs'].items():
  assert len(record['codes'])==len(r['ref'])
  tag=f"{r['num']}-{rd}-{name}"
  save(tag,record['codes'])
  r['saved'][name]=(p/(tag+'.wav')).stat().st_mtime_ns//1000000
tmp=p/f'view{rd}.tmp'
tmp.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')))
tmp.replace(p/f'view{rd}.json')

# Auxiliary analysis has no bearing on verified playback delivery.
try:
 from compare_audio import compare
 print('Acoustic measurements',len(compare(p,rd)),flush=True)
except Exception as exc:
 print('Audio comparison failed',repr(exc),flush=True)
