from catpitch import *
from melody import setup,render,encode,tensors,metrics,write
import time,json,numpy as np
for _ in range(150):
 if Path('cat-training.json').is_file():break
 time.sleep(2)
hist=json.loads(Path('cat-training.json').read_text())
net,data,test=setup();del data
styles,ids,ds=dataset('test')
assert [r[0] for r in test]==ids
ck=t.load('cat-best.pt',weights_only=True)
assert ck['styles']==styles and ck['epoch']==min(hist,key=lambda x:x[-1])[0]
m=Pitch(len(styles)).cuda().eval()
m.load_state_dict(ck['state'])
print('Best',ck['epoch'],flush=True)
@t.inference_mode()
def run():
 h,z,s,labels=batch(ds,t.arange(20))
 # Do not pass any reference pitch, voicing decisions, or phone durations into the sampler.
 draws=[m.sample(h,z,s,88001+k) for k in range(5)]
 assert all((v>=0).all() and (v<65).all() for v in draws)
 result=[];audio=[]
 for ix,r in enumerate(test):
  x,sp,_,_=tensors(r)
  _,base=encode(net,x,sp)
  phones=x[0]>1
  n=int(phones.sum())
  assert n==ds[4][ix]
  gt=r[8][phones.cpu().numpy(),:3]
  truthful=np.isfinite(gt)
  sent=dict(id=r[0],baseline=metrics(base,r),samples=[])
  preds=[]
  for k,draw in enumerate(draws):
   v=draw[ix,:n]
   # Nonvoiced regions receive the same fallback the frozen acoustic model saw in training.
   pr=base.clone()
   pitch=(v.float()+.5)/8-4
   pr[0,phones,:3]=t.where(v==64,base[0,phones,:3],pitch)
   assert t.equal(pr[...,3:],base[...,3:])
   pred=pitch.cpu().numpy()
   unvoice=(v==64).cpu().numpy()
   valid=truthful&(~unvoice)
   a,b=gt[valid],pred[valid]
   assert len(a)>2 and np.std(a)>0 and np.std(b)>0
   mm=metrics(pr,r)
   good=(labels[ix,:n].cpu().numpy()!=-100)
   sent['samples'].append(dict(sample=k+1,seed=88001+k,pairs=int(valid.sum()),
    corr=float(np.corrcoef(a,b)[0,1]),ratio=float(b.std()/a.std()),
    voicing_error=float((truthful[good]==unvoice[good]).mean()),
    used_r=mm['corr'],used_ratio=mm['ratio'],classes=v.tolist()))
   preds.append(pr)
  result.append(sent)
  if ix<4:audio.append(preds)
 write('catstats',dict(epoch=ck['epoch'],loss=hist,items=result))
 print('100 draws done',flush=True)
 for ix,ps in enumerate(audio):
  r=test[ix];codes=[]
  for pr in ps:
   codes.append(render(net,r,ix+1,pr))
  write('cat'+str(ix+1),dict(id=r[0],codes=codes,at=int(time.time()*1000)))
  print('Rendered',ix+1,flush=True)
run()
