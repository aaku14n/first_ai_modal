from pathlib import Path
import time,json,os,hashlib,pickle
os.umask(0o077)
deadline=time.monotonic()+2000
print('Waiting for completed R5 checkpoint',flush=True)
while time.monotonic()<deadline:
 s=json.loads(Path('status10.json').read_bytes())
 if s.get('phase')=='Cancelled':raise SystemExit()
 if (s.get('rd',0)>5 or s.get('rd')==5 and s.get('phase') in ('Round saved','Complete','Generating')):break
 time.sleep(2)
else:raise RuntimeError('R5 unavailable')
import torch as t
from melody import tensors,render,encode,write
from model import SpeechModel
t.set_num_threads(2)
assert t.cuda.device_count()==1 and 'A40' in t.cuda.get_device_name()
t.cuda.set_per_process_memory_fraction(.22)
state=t.load('resume10.pt',weights_only=True,map_location='cpu',mmap=True)
assert state['rd']==5 and state['updates']==23415 and state['acoustic_delay']==1
assert state['metrics'][-1]['weights']=='EMA' and state['metrics'][-1]['round']==5
print('Using EMA R5 at 23415',flush=True)
net=SpeechModel(len(state['vocab'])+1,len(state['speakers']),acoustic_delay=1)
net.load_state_dict(state['model'])
net=net.eval().requires_grad_(False).cuda()
data,vocab,spks=pickle.load(open('data.pkl','rb'))
assert vocab==state['vocab'] and spks==state['speakers']
test=[r for r in data if r[2]=='test']
del data,state
pitch=json.loads(Path('melody-catstats.json').read_bytes())
prior=json.loads(Path('melody-r4-draw5.json').read_bytes())
assert len(test)==4 and pitch['epoch']==6
with t.inference_mode():
 for i,r in enumerate(test,1):
  x,sp,ds,_=tensors(r)
  phones=x[0]>1
  row=pitch['items'][i-1]
  sample=row['samples'][4]
  other=prior['samples'][i-1]
  assert row['id']==r[0]==other['id'] and sample['sample']==other['draw']==5 and sample['seed']==other['seed']==88005
  v=t.tensor(sample['classes'],device='cuda')
  assert v.shape==(int(phones.sum()),3) and v.min()>=0 and v.max()<=64
  _,base=encode(net,x,sp)
  pr=base.clone()
  pr[0,phones,:3]=t.where(v==64,base[0,phones,:3],(v.float()+.5)/8-4)
  assert t.equal(pr[...,3:],base[...,3:])
  versions={}
  for name,features in [('predicted-sampled',base),('draw5',pr)]:
   versions[name]=render(net,r,i,features)
  write('r5-pair'+str(i),dict(id=r[0],num=i,rd=5,updates=23415,draw=5,seed=88005,versions=versions,at=int(time.time()*1000)))
  print('Saved pair',i,flush=True)
