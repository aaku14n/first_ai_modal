from melody import render,encode,tensors,write
from model import SpeechModel
import torch as t, json,time,hashlib,pickle
from pathlib import Path
t.set_num_threads(2)
t.cuda.set_per_process_memory_fraction(.22)
assert t.cuda.device_count()==1 and "A40" in t.cuda.get_device_name()
state=t.load('pitch-r4.pt',map_location='cpu',weights_only=True,mmap=True)
assert state['rd']==4 and state['updates']==18732
net=SpeechModel(len(state['vocab'])+1,len(state['speakers']),acoustic_delay=1)
net.load_state_dict(state['model'])
net=net.eval().requires_grad_(False).cuda()
data,vocab,spks=pickle.load(open('data.pkl','rb'))
assert vocab==state['vocab'] and spks==state['speakers']
test=[r for r in data if r[2]=='test'];del data
samples=json.loads(Path('round4.json').read_bytes())['samples']
pitch=json.loads(Path('melody-catstats.json').read_bytes())
assert len(test)==len(samples)==4 and pitch['epoch']==6
assert hashlib.sha256(Path('cat-best.pt').read_bytes()).hexdigest()=='550ede949ed7e2fdbc466f31f962dfb43fcf5e7279997b2859b6b61f14c172f9'
with t.inference_mode():
 inputs=[]
 for i,(r,ref) in enumerate(zip(test,samples),1):
  row=pitch['items'][i-1]
  assert row['id']==r[0]==ref['id'] and len(row['samples'])==5
  x,sp,ds,marks=tensors(r)
  _,base=encode(net,x,sp)
  if i==1:
   assert render(net,r,i,base)==ref['runs']['predicted-sampled']['codes']
   print('R4 baseline reproduced',flush=True)
  inputs.append((r,base,x[0]>1,row))
 # Use the same independent class sequences as R2 for the four prompts.
 for k in (5,1,2,3,4):
  out=[]
  for i,(r,base,phones,row) in enumerate(inputs,1):
   sample=row['samples'][k-1]
   assert sample['sample']==k and sample['seed']==88000+k
   v=t.tensor(sample['classes'],device='cuda')
   assert v.shape==(int(phones.sum()),3) and v.min()>=0 and v.max()<=64
   pr=base.clone()
   pr[0,phones,:3]=t.where(v==64,base[0,phones,:3],(v.float()+.5)/8-4)
   assert t.equal(pr[...,3:],base[...,3:])
   codes=render(net,r,i,pr)
   out.append(dict(id=r[0],draw=k,seed=sample['seed'],codes=codes))
  write('r4-draw'+str(k),dict(rd=4,updates=18732,samples=out,at=int(time.time()*1000)))
  print('Rendered',k,flush=True)
