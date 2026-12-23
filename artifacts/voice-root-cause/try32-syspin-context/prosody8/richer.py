from melody import setup,tensors,encode,metrics,render,write,stretch
import sys,os,json,collections,io,zipfile,re,random
import numpy as np
import torch as t
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from pauses import WORD
sys.path.insert(0,'../lib')
import pyarrow.parquet as pq
net,data,test=setup()
train=random.Random(4177).sample([r for r in data if r[2]=='train'],20000)
del data
keep={r[0] for r in train+test}
info={}
with zipfile.ZipFile('annotations.zip') as z:
 for name in z.namelist():
  if not name.endswith('.parquet'):continue
  for row in pq.ParquetFile(io.BytesIO(z.read(name))).read(columns=['id','style','text_raw']).to_pylist():
   if row['id'] in keep:info[row['id']]=(str(row['style'] or ''),row['text_raw'] or '')
assert set(info)==keep
counts=collections.Counter(info[r[0]][0] for r in train)
styles={v:i+1 for i,v in enumerate(sorted(k for k,c in counts.items() if k and c>=20))}
print('Styles',len(styles),counts.most_common(7),flush=True)
def extra(r):
 style,raw=info[r[0]]
 gap=[j for j,k in enumerate(r[3]) if k==1]
 size=len(gap)-1
 a=np.zeros((len(r[3]),13),np.float32)
 words=list(WORD.finditer(raw))
 if len(words)!=size:raw=r[1];words=list(WORD.finditer(raw))
 for j,(l,h) in enumerate(zip(gap,gap[1:])):
  if h<=l+1:continue
  sep=raw[words[j].end():words[j+1].start() if j+1<size else None] if len(words)==size else (raw[-1:] if j+1==size else '')
  punct=[float(bool(re.search(rx,sep))) for rx in ('[?？]','[!！]','[,;ः:—–-]','[।॥.…]')]
  for i in range(l+1,h):
   a[i]=[(i-l-1)/max(h-l-2,1),i==l+1,i==h-1,1/(h-i),j/max(1,size-1),i/(len(r[3])-1),1/(size-j),j==0,j+1==size,*punct]
 return t.tensor(a),styles.get(style,0)
def batch(rows):
 x=pad_sequence([t.tensor(r[3]) for r in rows],True).cuda()
 sp=t.tensor([r[7] for r in rows],device='cuda')
 with t.no_grad():h,y=encode(net,x,sp)
 v,s=zip(*(extra(r) for r in rows))
 z=pad_sequence(v,True).cuda()
 sty=t.tensor(s,device='cuda')[:,None].expand_as(x)
 tar=pad_sequence([t.from_numpy(r[8][:,:3]) for r in rows],True,padding_value=float('nan')).cuda()
 return h,y,z,sty,tar
class Head(nn.Module):
 def __init__(self):
  super().__init__()
  self.style=nn.Embedding(len(styles)+1,12,padding_idx=0)
  self.ctx=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,80),nn.GELU())
  self.out=nn.Sequential(nn.Linear(80+13+12+3,80),nn.GELU(),nn.Dropout(.2),nn.Linear(80,3))
  nn.init.zeros_(self.out[-1].weight);nn.init.zeros_(self.out[-1].bias)
 def forward(self,h,y,z,s):
  return y[...,:3]+self.out(t.cat([self.ctx(h),z,self.style(s),y[...,:3]],-1))
head=Head().cuda()
opt=t.optim.AdamW(head.parameters(),lr=.001,weight_decay=.05)
# Only valid phone thirds enter training. Cache frozen encoder features once.
train.sort(key=lambda r:len(r[3]))
buf=[]
for j in range(0,len(train),64):
 a=batch(train[j:j+64]);m=t.isfinite(a[-1]).any(-1)
 buf.append(tuple(x[m].half() if k==0 else x[m] for k,x in enumerate(a)))
features=tuple(t.cat(parts) for parts in zip(*buf))
del buf
print('Train phones',len(features[0]),'punctuated phones',int((features[2][:,-4:].sum(-1)>0).sum()),flush=True)
for epoch in range(5):
 losses=[]
 for idx in t.randperm(len(features[0]),device='cuda').split(1024):
  h,y,z,s,f=[x[idx] for x in features]
  p=head(h.float(),y,z,s)
  mask=t.isfinite(f)
  loss=((p-f.nan_to_num()).square()*mask).sum()/mask.sum()
  opt.zero_grad(set_to_none=True);loss.backward()
  t.nn.utils.clip_grad_norm_(head.parameters(),1.)
  opt.step()
  losses.append(loss.detach())
 print(epoch+1,float(t.stack(losses).mean()),flush=True)
t.save(dict(head=head.state_dict(),styles=styles,base=2),'melody-head.pt')
head.eval()
with t.inference_mode():
 runs=[];pred=[]
 for r in test:
  h,y,z,s,_=batch([r])
  a=y.clone();a[...,:3]=head(h,y,z,s)
  assert t.equal(a[...,3:],y[...,3:])
  pred.append(a);runs.append(dict(**metrics(a,r),style=info[r[0]][0],punct=int(z[...,-4:].sum())))
 write('rich',runs)
 print('Stats',np.median([r['corr'] for r in runs]),flush=True)
 for i,r in enumerate(test[:4],1):
  c=render(net,r,i,pred[i-1])
  write('new'+str(i),dict(id=r[0],cases={'context':c},at=int(__import__('time').time()*1000)))
  print('Done',i,flush=True)
