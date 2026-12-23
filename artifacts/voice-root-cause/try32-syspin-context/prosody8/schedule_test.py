"""Tests for variable duration, both delay settings and causal generation."""
import torch as t
from model import SpeechModel, SIZE
@t.inference_mode()
def check(net,device):
 net.eval()
 d=net.acoustic_delay
 x=t.tensor([[3,4,5],[3,4,0],[4,0,0]],device=device)
 dur=t.tensor([[1920,3*1920,6*1920],[1920,1920,0],[1920,0,0]],device=device)
 sp=t.zeros(3,dtype=t.long,device=device)
 lengths=t.tensor([10,2,1],device=device)
 raw=t.arange(240,device=device).reshape(3,10,8)
 valid=t.arange(10,device=device)[None,:]<lengths[:,None]
 raw[~valid]=-100
 rows=net.schedule(raw,lengths)
 assert rows.shape==(3,10+d,8)
 assert t.equal(net.unschedule(rows,10)[valid],raw[valid])
 for i,n in enumerate([10,2,1]):
  assert rows[i,:d,1:].eq(net.BOS).all()
  assert rows[i,n:,0].eq(net.END).all() and rows[i,n+d:,1:].eq(net.END).all()
 if d:
  assert rows[0,9,0]==raw[0,9,0] and t.equal(rows[0,9,1:],raw[0,8,1:])
  assert t.equal(rows[0,10,1:],raw[0,9,1:])
 ref=net(x,sp,dur,raw,scheduled=True)[0]
 for k in range(8):
  change=rows.clone();change[0,3,k]+=12
  mod=net(x,sp,dur,net.unschedule(change,10),scheduled=True)[0]
  assert t.equal(ref[0,:3],mod[0,:3])
  assert t.equal(ref[0,3,:k+1],mod[0,3,:k+1])
  assert not t.equal(ref[0,4,0],mod[0,4,0]), k
  assert not t.equal(ref[0,7,1:],mod[0,7,1:]), k
 seq,_,_,_,ids=net(x,sp,dur)
 assert t.equal(seq.argmax(-1)[valid],ids[valid])
 replay=net(x,sp,dur,ids)[0]
 err=(seq[valid]-replay[valid]).abs().max().item()
 assert err<.003,err
 changed=x.clone();changed[0,2]=6
 alt=net(changed,sp,dur,raw,scheduled=True)[0]
 assert not t.allclose(alt[0,:4],ref[0,:4],atol=1e-5,rtol=1e-5)
 assert not t.allclose(alt[0,4],ref[0,4])
 rng=t.Generator(device=device).manual_seed(103)
 scores,_,_,_,picked=net(x,sp,dur,temperature=.7,top_k=50,generator=rng)
 assert scores[:,:,:, :].topk(50,dim=-1).indices[:,:,0].eq(picked[:,:,0,None]).any(-1)[valid].all()
 assert t.equal(scores.argmax(-1)[:,:,1:][valid],picked[:,:,1:][valid])
 assert t.equal(net.corrupt_history(rows,1.),rows)
 vals=t.zeros(3,3,6,device=device)
 a=net(x,sp,dur,raw,features=vals)[0]
 for j in range(6):
  changed=vals.clone();changed[0,0,j]=1.
  assert not t.equal(a[0,0],net(x,sp,dur,raw,features=changed)[0][0,0])
 scored,_,_,_,sampled=net(x,sp,dur,features=vals,acoustic_temp=.6,acoustic_seed=7443)
 assert (scored.argmax(-1)[valid][:,1:]!=sampled[valid][:,1:]).any()
 assert scored[valid][:,1:].topk(250,-1).indices.eq(sampled[valid][:,1:,None]).any(-1).all()
 replay=net(x,sp,dur,sampled,features=vals)[0]
 assert (scored[valid]-replay[valid]).abs().max().item()<.003
 net.train()
 err_rows=net.corrupt_history(rows,1.)
 diff=err_rows.ne(rows)
 assert t.equal(diff.sum(-1),rows.lt(SIZE).any(-1).long())
 assert not (diff & rows.ge(SIZE)).any()
 net.eval()
 return dict(sampled_replay=True,prosody=6,full_sentence=True,corruption=True,top50=True,delay=d,history_inputs=8,causal=True,roundtrip=True,max_replay_error=err)
if __name__=='__main__':
 t.set_num_threads(2)
 t.manual_seed(314159)
 for d in (0,1):print(check(SpeechModel(9,3,acoustic_delay=d),'cpu'))
