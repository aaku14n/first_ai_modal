from catpitch import *
import time,os,json,random
t.set_num_threads(2);t.manual_seed(793);t.cuda.set_per_process_memory_fraction(.16)
assert 'A40' in t.cuda.get_device_name()
for i in range(120):
 if Path('cat-styles.pt').exists():break
 time.sleep(2)
styles,ids,data=dataset('train')
_,vs,val=dataset('val');_,ts,_=dataset('test')
assert set(ids).isdisjoint(vs+ts) and set(ts).isdisjoint(vs)
m=Pitch(len(styles)).cuda()
m.eval()
with t.no_grad():
 h,z,s,y=batch(data,t.arange(1024,1028))
 y=y.clone().clamp_min(0)
 ref=m(h,z,s,y)
 for k in range(3):
  mod=y.clone();mod[:,4,k]=(y[:,4,k]+5)%65
  out=m(h,z,s,mod)
  assert t.equal(out[:,:4],ref[:,:4]) and t.equal(out[:,4,:k+1],ref[:,4,:k+1])
  assert not t.equal(out[:,5],ref[:,5])
  if k<2:assert not t.equal(out[:,4,k+1],ref[:,4,k+1])
 print('No future pitch leakage, previous choices active',flush=True)
opt=t.optim.AdamW(m.parameters(),lr=.0006,weight_decay=.05,fused=True)
jobs=list(t.arange(len(ids)).split(64))
sched=t.optim.lr_scheduler.OneCycleLR(opt,.0006,total_steps=len(jobs)*6,pct_start=.08)
best=1e9;hist=[]
for ep in range(1,7):
 m.train();random.Random(ep+99).shuffle(jobs);losses=[]
 for ix in jobs:
  h,z,s,y=batch(data,ix)
  opt.zero_grad(set_to_none=True)
  with t.autocast('cuda',dtype=t.bfloat16):
   loss=F.cross_entropy(m(h,z,s,y).reshape(-1,65),y.flatten())
  loss.backward();t.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
  opt.step();sched.step();losses.append(loss.detach())
 m.eval();v=0.;n=0
 with t.inference_mode():
  for ix in t.arange(len(vs)).split(16):
   h,z,s,y=batch(val,ix)
   v+=float(F.cross_entropy(m(h,z,s,y).reshape(-1,65),y.flatten(),reduction='sum'))
   n+=int((y>=0).sum())
 hist.append([ep,float(t.stack(losses).mean()),v/n])
 print(hist[-1],flush=True)
 if v/n<best:
  best=v/n
  t.save(dict(state=m.state_dict(),styles=styles,epoch=ep,round=2),'cat-best.tmp')
  os.replace('cat-best.tmp','cat-best.pt')
Path('cat-training.json').write_text(json.dumps(hist))
print('Complete',flush=True)
