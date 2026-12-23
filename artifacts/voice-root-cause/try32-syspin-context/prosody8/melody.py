import sys,os,time,math,json,pickle,random,collections
from pathlib import Path
import numpy as np
import torch as t
from model import SpeechModel,positions
from pauses import punctuation
os.umask(0o077)
def write(name,obj):
 p=Path('melody-'+name+'.json')
 q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')));q.replace(p)
def setup():
 t.set_num_threads(2)
 assert t.cuda.device_count()==1 and 'A40' in t.cuda.get_device_name()
 t.cuda.set_per_process_memory_fraction(.22)
 t.manual_seed(314159)
 data,vocab,spks=pickle.load(open('data.pkl','rb'))
 state=t.load('pitch-r2.pt',map_location='cpu',weights_only=True,mmap=True)
 assert state['rd']==2 and state['vocab']==vocab and state['speakers']==spks
 net=SpeechModel(len(vocab)+1,len(spks),acoustic_delay=1)
 net.load_state_dict(state['model'])
 net=net.eval().requires_grad_(False).cuda()
 norm=lambda r:''.join(r[1].split())
 seen={norm(r) for r in data if r[2]=='train'}
 test=[r for r in data if r[2]=='test']
 valid=[r for r in data if r[2]=='validation' and norm(r) not in seen and 2 not in r[3] and np.isfinite(r[8][:,:3]).sum()>=25 and 25<=len(r[6])<=120]
 random.Random(314159).shuffle(valid)
 used={norm(r) for r in test}
 for r in valid:
  if norm(r) in used:continue
  test.append(r);used.add(norm(r))
  if len(test)==20:break
 assert len(test)==len(used)==20 and used.isdisjoint(seen)
 return net,data,test
def encode(net,x,sp):
 h=net.phones(x)+net.speaker(sp)[:,None]
 h=net.encoder(h+positions(x.size(1),h),src_key_padding_mask=x.eq(0))
 return h,net.prosody(h).float()
def metrics(pr,r):
 f=r[8][:,:3];g=pr[0,:,:3].detach().cpu().numpy()
 mask=np.isfinite(f)
 a,b=f[mask],g[mask]
 assert len(a)>3 and np.std(b)>0 and np.std(a)>0
 return dict(id=r[0],n=len(a),corr=float(np.corrcoef(a,b)[0,1]),ratio=float(b.std()/a.std()),mse=float(np.mean((a-b)**2)))
def tensors(r):
 return [t.tensor([z],device='cuda') for z in (r[3],r[7],r[4],punctuation(r[1],r[3]))]
def stretch(pr,x,k):
 v=pr.clone()
 m=x.gt(1)
 f=v[...,:3]
 center=f[m].mean()
 f[m]=center+(f[m]-center)*k
 assert t.equal(v[...,3:],pr[...,3:]) and abs(f[m].mean()-center)<.0001
 return v
def render(net,r,i,pr):
 x,sp,ds,marks=tensors(r)
 rng=t.Generator(device=x.device).manual_seed(314159+i)
 out=net(x,sp,ds,temperature=.7,top_k=50,generator=rng,marks=marks,features=pr,acoustic_temp=.6,acoustic_seed=7443+i)
 assert t.equal(out[2],ds)
 codes=out[4][0]
 assert codes.shape==r[6].shape and 0<=codes.min() and codes.max()<2048
 return codes.tolist()
@t.inference_mode()
def main():
 net,data,test=setup()
 runs=[];pred=[]
 for r in test:
  x,sp,ds,marks=tensors(r)
  _,pr=encode(net,x,sp)
  pred.append(pr);runs.append(metrics(pr,r))
 write('stats',runs)
 print('Stats',len(runs),np.median([x['corr'] for x in runs]),flush=True)
 for i,r in enumerate(test[:4],1):
  x=tensors(r)[0]; pr=pred[i-1]
  cases={str(k):render(net,r,i,pr if k==1 else stretch(pr,x,k)) for k in (1,2,3)}
  write(str(i),dict(id=r[0],cases=cases,at=int(time.time()*1000)))
  print('Audio',i,flush=True)
if __name__=='__main__':main()
