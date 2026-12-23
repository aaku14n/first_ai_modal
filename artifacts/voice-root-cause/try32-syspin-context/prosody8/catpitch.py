import torch as t, math
from torch import nn
from torch.nn import functional as F
from pathlib import Path
D=128
def dataset(part):
 styles,indices=t.load('cat-styles.pt',weights_only=True)
 _,(ids,h,z,_,labels,sizes)=t.load('cat-'+part+'.pt',mmap=True,weights_only=True)
 assert len(indices[part])==len(ids)
 return styles,ids,(h,z,indices[part],labels.long(),sizes,sizes.cumsum(0)-sizes)
def batch(data,idx):
 h,z,sty,lab,n,beg=data
 j=t.arange(int(n[idx].max()))[None,:]
 at=beg[idx,None]+j
 pad=j>=n[idx,None]
 at[pad]=0
 y=lab[at].masked_fill(pad[:,:,None],-100)
 return h[at].cuda().float(),z[at].cuda(),sty[idx].cuda(),y.cuda()
class Pitch(nn.Module):
 def __init__(self,ns):
  super().__init__()
  self.text=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,D))
  self.style=nn.Embedding(ns+1,16,padding_idx=0)
  self.meta=nn.Linear(29,D)
  self.emb=nn.Embedding(67,32)
  self.history=nn.Linear(96,D)
  self.tr=nn.ModuleList([nn.TransformerEncoderLayer(D,4,384,dropout=.15,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
  self.norm=nn.LayerNorm(D)
  self.heads=nn.ModuleList([nn.Linear(D+32*i,65) for i in range(3)])
 def inputs(self,h,z,s):
  return self.text(h)+self.meta(t.cat([z,self.style(s)[:,None].expand(-1,z.size(1),-1)],-1))
 def transform(self,text,previous):
  n=text.shape[1]
  a=text+self.history(self.emb(previous).flatten(-2))
  mask=t.ones(n,n,device=a.device,dtype=t.bool).triu(1)
  for layer in self.tr:a=layer(a,src_mask=mask,is_causal=True)
  return self.norm(a)
 def forward(self,h,z,s,y):
  codes=y.masked_fill(y<0,66)
  prev=F.pad(codes[:,:-1],(0,0,1,0),value=65)
  a=self.transform(self.inputs(h,z,s),prev)
  return t.stack([hd(t.cat([a,self.emb(codes[...,:i]).flatten(-2)],-1)) for i,hd in enumerate(self.heads)],2)
 @t.inference_mode()
 def sample(self,h,z,s,seed):
  rng=t.Generator(device=h.device).manual_seed(seed)
  text=self.inputs(h,z,s)
  stream=t.full((len(h),h.size(1)+1,3),65,dtype=t.long,device=h.device)
  for j in range(h.size(1)):
   a=self.transform(text[:,:j+1],stream[:,:j+1])[:,-1]
   for k,hd in enumerate(self.heads):
    v=t.cat([a,self.emb(stream[:,j+1,:k]).flatten(-2)],-1)
    stream[:,j+1,k]=t.multinomial(hd(v).float().softmax(-1),1,generator=rng)[:,0]
  return stream[:,1:]
