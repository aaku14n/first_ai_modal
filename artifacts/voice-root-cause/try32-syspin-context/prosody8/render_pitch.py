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
from compare_audio import tracks,measure
import csv
stats=json.loads((p/'melody-stats.json').read_bytes())
labels=json.loads((p.parent/'large8/phone-targets.json').read_bytes())
enriched=(p/'melody-new4.json').is_file()
table=[]
for i,(r,label) in enumerate(zip(result,labels,strict=True),1):
 j=json.loads((p/f'melody-{i}.json').read_bytes())
 assert j['id']==label['id']==r['id']==stats[i-1]['id']
 cases=j['cases']
 assert cases['1']==r['runs']['predicted-sampled']['codes']
 if enriched:
  new=json.loads((p/f'melody-new{i}.json').read_bytes())
  assert new['id']==j['id']
  cases.update(new['cases'])
 cases['recorded']=r['runs']['pitch-sampled']['codes']
 ref=tracks(p.parent/f'large8/{i}-original.wav',label['samples'])
 for k,codes in cases.items():
  name=f'{i}-2-x{k}'
  assert len(codes)==len(r['ref'])
  path=p/(name+'.wav')
  if k in ('1','recorded'):
   path=p/(f'{i}-2-'+('predicted' if k=='1' else 'pitch')+'-sampled.wav')
  else:save(name,codes)
  target=tracks(path,label['samples'])
  a,b=ref[0],target[0];mask=(a>0)&(b>0)
  a=12*np.log2(a[mask]);b=12*np.log2(b[mask])
  table.append(dict(clip=i,variant=k,id=j['id'],phone_r=round(stats[i-1]['corr'],3),
   decoded_r=round(float(np.corrcoef(a,b)[0,1]),3),iqr=round(float(np.diff(np.percentile(b,[25,75]))[0]),3),
   original_iqr=round(float(np.diff(np.percentile(a,[25,75]))[0]),3),
   **measure(ref,target,codes),saved=path.stat().st_mtime_ns//1000000))
with (p/'melody-results.csv').open('w') as a:
 w=csv.DictWriter(a,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
for k in cases:
 sub=[r for r in table if r['variant']==k]
 print(k,[[r[x] for r in sub] for x in ('pitch_error_semitones','decoded_r','iqr')],flush=True)
temp=p/'melody-results.tmp'
temp.write_text(json.dumps(table,allow_nan=False));temp.replace(p/'melody-results.json')
