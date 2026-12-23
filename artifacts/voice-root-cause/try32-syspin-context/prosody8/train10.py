import sys
sys.path.insert(0,'../lib')
import json,time,os,pickle,random,math,hashlib
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from model import SpeechModel,SIZE
from schedule_test import check
from pauses import punctuation, pause_loss, counts, summarize, interior, MIN_PAUSE
import argparse,copy
from optimization import rate_at,update_ema,masked_mse
parser=argparse.ArgumentParser()
parser.add_argument('--acoustic_delay',type=int,choices=(0,1),default=1)
delay=parser.parse_args().acoustic_delay
from torch.nn.utils.rnn import pad_sequence
os.umask(0o077)
assert t.cuda.device_count()==1 and 'A40' in t.cuda.get_device_name()
t.manual_seed(314159);t.set_num_threads(2)
start=time.monotonic()
def status(phase,**d):
 temp=Path('status10.tmp')
 temp.write_text(json.dumps(dict(phase=phase,seconds=round(time.monotonic()-start,2),**d),allow_nan=False))
 temp.replace('status10.json')
 print(phase,d,flush=True)
assert not Path('resume10.pt').exists()
status('Loading')
rows,vocab,speakers=pickle.load(open('data.pkl','rb'))
assert len(speakers)>1
def unpack(r):
 key,txt,split,tok,dur,conf,codes,spk,features=r
 return key,txt,t.tensor(tok),t.tensor(dur),t.tensor(conf,dtype=t.float),t.tensor(codes,dtype=t.long),spk,t.tensor(punctuation(txt,tok)),t.from_numpy(features)
train,val,test=[[unpack(r) for r in rows if r[2]==part] for part in ('train','validation','test')]
assert list(map(len,(train,val,test)))==[74918,727,4]
assert not set(z[1] for z in test)&set(z[1] for z in train+val)
del rows
updates_per_round=math.ceil(len(train)/16)
def pad(batch):
 return [pad_sequence([r[i] for r in batch],batch_first=True,padding_value=-100 if i==5 else 0).cuda() for i in (2,3,4,5,7)]+[t.tensor([r[6] for r in batch],device='cuda'),pad_sequence([r[8] for r in batch],batch_first=True,padding_value=float('nan')).cuda()]
def batches(ds,shuffle=False):
 ids=sorted(range(len(ds)),key=lambda i:len(ds[i][5]))
 rng=random.Random(314159+rd-1 if shuffle else 314159)
 groups=[]
 for k in range(0,len(ids),256):
  block=ids[k:k+256]
  if shuffle:rng.shuffle(block)
  groups.extend([block[i:i+16] for i in range(0,len(block),16)])
 if shuffle:rng.shuffle(groups)
 assert sorted(j for b in groups for j in b)==list(range(len(ds)))
 return [[ds[i] for i in b] for b in groups]
def code_loss(books):
 # Layer one and the entire acoustic group each receive half the code loss.
 return 0.5*(books[0]+books[1:].mean())

def pieces(group):
 # Bound the padded frame count while retaining a 16-clip optimizer update.
 size=max(1, min(len(group),2600//(1+max(len(r[5]) for r in group))))
 for i in range(0,len(group),size):
  yield group[i:i+size]

def objective(batch,corruption=0.):
 tokens,dur,conf,codes,marks,speaker,features=pad(batch)
 with t.autocast('cuda',dtype=t.bfloat16):
  logits,ticks,_,_,y,pp,pred=net(tokens,speaker,dur,codes,scheduled=True,corrupt=corruption,marks=marks,timing_info=True,features=features if net.training else None)
  codes=y.masked_fill(y>=SIZE,-100)
  ce=F.cross_entropy(logits.flatten(0,2),codes.flatten(),reduction='none').view_as(codes)
  books=(ce.sum(1)/codes.ne(-100).sum(1).clamp_min(1)).mean(0)
  wt=conf.masked_fill(tokens==0,0)
  td=F.smooth_l1_loss(ticks.float(),t.log1p(dur.float()/240),reduction='none')
  timing=((td*wt).sum(1)/wt.sum(1).clamp_min(1)).mean()
  pitch=masked_mse(pred[...,:3],features[...,:3])
  energy=masked_mse(pred[...,3:],features[...,3:])
  loss=.2*(pitch+energy)+code_loss(books)+.25*timing+.25*pause_loss(tokens,dur,conf,pp)
 if net.training:
  return loss,books.detach()
 plan=net.predict_samples(tokens,ticks,pp)
 return loss,books.detach(),counts(tokens,dur,plan,conf),pp[0].sigmoid()[interior(tokens)&conf.gt(0)],dur[interior(tokens)&conf.gt(0)].ge(MIN_PAUSE),t.stack((pitch,energy))
net=SpeechModel(len(vocab)+1,len(speakers),acoustic_delay=delay).cuda()
opt=t.optim.AdamW(net.parameters(),lr=1e-4,betas=(.9,.98),weight_decay=.05,fused=True)
def probe():return check(net,'cuda')
checks=probe()
student=net
ema=copy.deepcopy(student).eval().requires_grad_(False)
train_stats=t.from_numpy(np.load('train_stats.npy'))
config=dict(parameters=sum(w.numel() for w in net.parameters()),width=768,text_layers=6,temporal_layers=12,depth_width=512,depth_layers=6,full_sentence=True,delay=delay,loss_weights=[.5]+[.5/7]*7,clips=[2,4,6,8,10],timing="recorded",dropout=.2,weight_decay=.05,ema=.999,warmup=40,
            learning_rate=1e-4,final_lr=1e-5,decay='cosine',normalization='training-speaker log F0 and energy',
            acoustic_temperature=.6,acoustic_top_k=250,validation='EMA predicted pitch and energy',
            prosody_loss_weights=[.2,.2],max_rounds=10)
Path('config.json').write_text(json.dumps(config))
status('Preflight',probe=checks,config=config)
metrics=[]
trainprobe=random.Random(3773).sample(train,len(val))
best=None
for rd in range(1,11):
 net=student.train()
 jobs=batches(train,True);losses=[];seen=0;secs=0.
 for step,group in enumerate(jobs,1):
  update=(rd-1)*updates_per_round+step
  lr=rate_at(update,updates_per_round*10)
  opt.param_groups[0]['lr']=lr
  opt.zero_grad(set_to_none=True)
  corruption=.15*min(1.,((rd-1)*updates_per_round+step)/10000.)
  loss=0.
  for part in pieces(group):
   value,_=objective(part,corruption)
   value=value*(len(part)/len(group))
   value.backward()
   loss=loss+value.detach()
  if step==1:
   assert net.condition.weight.grad.abs().sum(0).gt(0).all()
   assert net.prosody[-1].weight.grad.abs().sum(1).gt(0).all()
   assert net.speaker.weight.grad.abs().sum()>0
   assert net.pause.net[-1].weight.grad.abs().sum(1).gt(0).all()
   for w in [net.depth.out.w,net.depth.project.w,*[b.qkv.w for b in net.depth.core[:-1]]]:
    assert (w.grad.abs().sum((1,2))>0).all()
  t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
  opt.step()
  update_ema(ema,net,update)
  seen+=len(group);secs+=sum(r[3].sum().item() for r in group)/24000
  losses.append(loss.detach())
  if step in (1,10) or step%25==0 or step==len(jobs):
   status('Training',lr=lr,ema_updates=update,peak_mib=t.cuda.max_memory_allocated()//1048576,corrupt=corruption,rd=rd,step=step,total=len(jobs),update=(rd-1)*updates_per_round+step,clips=seen,hours=round(secs/3600,4),batch=len(group),audio_seconds=sum(r[3].sum().item() for r in group)/24000,loss=float(t.stack(losses).mean()));losses=[]
 assert seen==len(train)
 net=ema.eval()
 status('Evaluation',rd=rd,weights='EMA',lr=lr)
 with t.inference_mode():
  # Choose the decision threshold from training examples only. No inference quota.
  fits=[(len(g),objective(g)) for group in batches(trainprobe) for g in pieces(group)]
  fit=sum(n*z[1] for n,z in fits)/len(trainprobe)
  probs=t.cat([z[3] for _,z in fits])
  rate=t.cat([z[4] for _,z in fits]).float().mean()
  net.pause.cutoff.copy_(t.quantile(probs,1-rate))
  results=[(len(g),objective(g)) for group in batches(val) for g in pieces(group)]
  dev=sum(n*z[1] for n,z in results)/len(val)
  aux=sum(n*z[5] for n,z in results)/len(val)
  pauses=summarize(sum(z[2] for _,z in results))
  pauses.update(threshold=net.pause.cutoff.item(),train_rate=rate.item())
  del fits,results
  assert t.isfinite(dev).all() and t.isfinite(fit).all()
  status('Evaluation',rd=rd,validation=float(code_loss(dev)),count=len(val))
  assert step==updates_per_round and all(t.isfinite(a).all() for a in net.parameters())
  metrics.append(dict(round=rd,lr=lr,weights="EMA",pitch_mse=aux[0].item(),energy_mse=aux[1].item(),pauses=pauses,train=float(code_loss(fit)),loss=float(code_loss(dev)),validation=dev.tolist(),seconds=round(time.monotonic()-start,1)))
  stop=rd>=3 and all(metrics[j]['loss']>metrics[j-1]['loss'] and metrics[j]['train']<metrics[j-1]['train'] for j in [-2,-1])
  if best is None or metrics[-1]['loss']<best['loss']:
   best=metrics[-1]
   t.save(dict(config=config,train_stats=train_stats,acoustic_delay=delay,model=net.state_dict(),vocab=vocab,speakers=speakers,updates=step*rd,rd=rd),'best10.tmp')
   Path('best10.tmp').replace('best10.pt')
  Path('loss.tmp').write_text(json.dumps(dict(metrics=metrics,best=best['round'],stop=stop)))
  Path('loss.tmp').replace('loss.json')
  t.save(dict(config=config,train_stats=train_stats,acoustic_delay=delay,model=net.state_dict(),student=student.state_dict(),opt=opt.state_dict(),vocab=vocab,speakers=speakers,updates=step*rd,rd=rd,metrics=metrics,cpu_state=t.get_rng_state(),gpu_state=t.cuda.get_rng_state()),'resume.tmp')
  Path('resume.tmp').replace('resume10.pt')
  if rd in (1,10):checks=probe()
  if rd not in config["clips"] and not stop:
   status('Complete' if stop else 'Round saved',rd=rd,step=step*rd,clips=seen*rd,hours=secs*rd/3600,best=best["round"],early=stop)
   if stop:break
   continue
  assert net is ema and not net.training
  # Four prompts. Original timing is held fixed across the full 2 x 2 x 2 comparison.
  result=[]
  for n,row in enumerate(test,1):
   x,ds,_,truth,marks,sp,features=pad([row])
   item=dict(temperature=.7,top_k=50,seed=314159+n,id=row[0],text=row[1],voice=row[6],speaker=speakers[row[6]],num=n,ref=truth[0].tolist(),runs={})
   modes=[(label,temp) for temp in (.6,0.) for label in ('predicted','pitch','energy','both')]
   ft=features.repeat(len(modes),1,1)
   # Decode each condition separately. Each comparison
   # starts with the same per-clip random seed, so use identical streams per condition.
   for j,(label,temp) in enumerate(modes):
    f=ft[j:j+1]
    if label not in ('pitch','both'):f[...,:3]=float('nan')
    if label not in ('energy','both'):f[...,3:]=float('nan')
    rng=t.Generator(device=x.device).manual_seed(314159+n)
    scores,_,plan,_,actual=net(x,sp,ds,temperature=.7,top_k=50,generator=rng,marks=marks,
                              features=f,acoustic_temp=temp,acoustic_seed=7443+n)
    assert t.equal(plan,ds) and actual.shape==truth.shape and actual.min()>=0 and actual.max()<SIZE
    mode=label+('-sampled' if temp else '-greedy')
    item['runs'][mode]=dict(codes=actual[0].tolist(),rd=rd,temperature=temp,time=round(time.time()*1000))
    del scores
   result.append(item)
   status('Generating',rd=rd,done=n,weights='EMA')
  report=dict(samples=result,validation=dev.tolist(),checks=checks,clips=seen,hours=secs/3600,updates=rd*step,rd=rd,metrics=metrics,config=config)
  Path('report.tmp').write_text(json.dumps(report,separators=(',',':'),allow_nan=False))
  Path('report.tmp').rename(f'round{rd}.json')
  status('Complete' if rd==10 or stop else 'Round saved',rd=rd,step=rd*step,clips=seen*rd,hours=secs*rd/3600,best=best["round"],early=stop)
  if stop:break
