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
val=random.Random(8001).sample([r for r in data if r[2]=='validation' and r[0] not in {a[0] for a in test} and 2 not in r[3]],128)
del data
keep={r[0] for r in train+val+test}
info={};uv={}
def mask(a):
 f=np.array(a['pitch_hz'],float);v=np.array(a['voicing'],float)
 hop=a['pitch_hop'];p=a['phones']
 left=np.array([x['start']//hop for x in p])
 width=np.array([(x['end']+hop-1)//hop for x in p])-left
 lengths=width[:,None]//3+(np.arange(3)<(width%3)[:,None])
 stop=left[:,None]+np.cumsum(lengths,1)
 start=stop-lengths
 low=np.r_[0,np.cumsum(np.isfinite(v)&(v<.5))]
 return (lengths>0)&(stop<=len(v))&((low[stop.clip(0,len(v))]-low[start.clip(0,len(v))])==lengths)

with zipfile.ZipFile('annotations.zip') as z:
 for name in z.namelist():
  if not name.endswith('.parquet'):continue
  pf=pq.ParquetFile(io.BytesIO(z.read(name)))
  for b in pf.iter_batches(batch_size=128,columns=['id','style','text_raw','annotation']):
   for row in b.to_pylist():
    if row['id'] not in keep:continue
    key=row['id'];style=row['style'] or 'Unlabeled'
    if 'ivr' in str(style).lower() or re.search(r'(^|[_-])ivr([_-]|$)',key,re.I):style='IVR'
    if 'extempore' in str(style).lower():style='Extempore'
    info[key]=(str(style),row['text_raw'] or '')
    uv[key]=mask(json.loads(row['annotation']))
assert set(info)==keep
counts=collections.Counter(info[r[0]][0] for r in train)
styles={v:i+1 for i,v in enumerate(sorted(k for k,c in counts.items() if k and (c>=20 or k in ("IVR","Extempore"))))}
print('Styles',len(styles),dict(counts),flush=True)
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

def collect(rows):
 ids=[];features=[];metadata=[];styles1=[];labels=[];sizes=[]
 for j in range(0,len(rows),64):
  z=rows[j:j+64]
  x=pad_sequence([t.tensor(r[3]) for r in z],True).cuda()
  sp=t.tensor([r[7] for r in z],device='cuda')
  with t.inference_mode():h,y=encode(net,x,sp)
  h=h.half().cpu()
  for i,r in enumerate(z):
   idx=np.flatnonzero(np.array(r[3])>1)
   meta,s=extra(r)
   f=r[8][idx,:3]
   assert f.shape==uv[r[0]].shape
   target=np.where(np.isfinite(f),np.clip(np.floor((f+4)*8),0,63),np.where(uv[r[0]],64,-100))
   ids.append(r[0]);features.append(h[i,idx]);metadata.append(meta[idx]);styles1.append(s);sizes.append(len(idx));labels.append(t.tensor(target,dtype=t.int16))
 out=(ids,t.cat(features),t.cat(metadata),t.tensor(styles1),t.cat(labels),t.tensor(sizes))
 print('Packed',len(ids),out[1].shape,[(v,int((out[4]==v).sum())) for v in (64,-100)],flush=True)
 return out
train.sort(key=lambda r:len(r[3]))
for tag,rows in [('test',test),('val',val),('train',train)]:
 t.save((styles,collect(rows)),f'cat-{tag}.tmp')
 os.replace(f'cat-{tag}.tmp',f'cat-{tag}.pt')
print('Ready',flush=True)
