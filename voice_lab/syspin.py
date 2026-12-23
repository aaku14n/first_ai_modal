"""Read the local SYSPIN training feed for the standard Voice Lab monitor."""
import json
import re
from pathlib import Path

base=Path('artifacts/voice-root-cause/try32-syspin-context')
full_run='syspin-mimi8-full'
scheduled_run='syspin-mimi8-scheduled'
pause_run='syspin-mimi8-pause'
large_run='syspin-mimi8-large'
prosody_run='syspin-mimi8-prosody'
keys={prosody_run:'prosody8',large_run:'large8',pause_run:'pause8',scheduled_run:'causal8',full_run:'full-delay8','syspin-dac8-rerun':'dacrepeat','syspin-dac8':'dac5','syspin-mimi8-depth':'depth','syspin-mimi8':'ten','syspin-mimi8-nohistory':'nohistory'}

def feed(key='syspin-mimi8'):
 full=key in (prosody_run,large_run,pause_run,scheduled_run,full_run)
 repeat=key=='syspin-dac8-rerun'
 rounds=30 if repeat else 10
 dac=repeat or key=='syspin-dac8'
 steps,count,hours=(304,2432,4.999995601851852) if dac else (1197,19150,39.59485547453705)
 root=base/keys[key]
 if not (root/'live.json').exists(): return None
 d=json.loads((root/'live.json').read_bytes())
 s=d['state']
 if full:
  meta=d['data_meta']
  count=meta['training']
  steps=(count+15)//16
  hours=meta['train_hours']
 metrics=d.get('metrics',[])
 m=metrics[-1] if metrics else {}
 rd=s.get('rd',m.get('round',1))
 within=s['step'] if s.get('phase') in ('Training','Cancelled') else (steps if metrics else 0)
 if full and s['phase'] in ('Evaluation','Generating','Round saved','Complete'):within=steps
 step=steps*(rd-1)+within
 ts=d['at']/1000
 clips=s['clips'] if s.get('phase') in ('Training','Cancelled') else (count if within else 0)
 phase={'Evaluation':'Validating','Generating':'Rendering','Round saved':'Training','Complete':'Completed'}.get(s['phase'],s['phase'])
 points=[[x['round']*steps,x.get('lr',.0001),x['train'],x['loss']] for x in metrics]
 if full and (root/'batches.json').exists():
  # Show the current batch curve until the first complete round is available.
  recent=json.loads((root/'batches.json').read_bytes())
  if not metrics:points=recent
 lr=s.get('lr',m.get('lr',.0001*min(step/40,1)))
 if key==prosody_run and metrics and s['phase']=='Training':points.append([step,lr,None,None])
 total=rounds*steps
 summary=dict(id=key,title='Hindi · Mimi 8 · Pitch + energy · EMA' if key==prosody_run else 'Hindi · Mimi 8 · 304M · Full sentence' if key==large_run else 'Hindi · Full dataset · Mimi 8 · Pause prediction' if key==pause_run else 'Hindi · Full dataset · Mimi 8 · Causal text + acoustic delay' if key==scheduled_run else 'Hindi · Full dataset · Mimi 8 · Lookahead only' if full else 'SYSPIN Hindi male · DAC 8 · Rerun' if repeat else 'SYSPIN Hindi male · DAC 8 · Depth transformer' if dac else 'SYSPIN Hindi male · Mimi 8 · '+('Depth transformer' if key.endswith('-depth') else 'No audio history' if key.endswith('-nohistory') else 'History up to 240'),source='A40 · Try 32',time=ts,state=phase,step=step,lr=lr,rateType='Scheduled',loss=(m.get('train') if metrics or not full else s.get('loss')),validation=m.get('loss'),batch=8 if dac else 16,clips=count,target=total,points=len(points))
 text=dict(step=step,total=total,heartbeat=ts,phase=phase,clip_round=rd,clip_rounds=rounds,clip_step=within,clip_limit=steps,epoch=rd,round_step=within,round_steps=steps,round_clips=clips,hours=(rd-1)*hours+(s['hours'] if s['phase'] in ('Training','Cancelled') else hours if within else 0),unique_hours=hours,speakers=meta['speakers'] if full else 1,unique=count,seen=(rd-1)*count+clips,seconds_per_step=s.get('seconds',0)/step if step else None)
 if key in (prosody_run,scheduled_run,pause_run,large_run):
  text.update(batch=s.get('batch',16),batch_duration=s.get('audio_seconds'),history_corruption=s.get('corrupt'))
 if key in (prosody_run,pause_run,large_run):
  text['timing']=[dict(step=z['round']*steps,round=z['round'],**z['pauses']) for z in metrics if 'pauses' in z]
  comp=root/'comparison.json'
  if comp.is_file():
   cmp=json.loads(comp.read_bytes())
   text['comparison']={k:cmp[k] for k in ('rd','saved','ids')}
 if key==prosody_run:
  text.update(lr=lr,peak=s.get('peak_mib',0)/1024,pitchMSE=m.get('pitch_mse'),energyMSE=m.get('energy_mse'))
 reference_root=base/keys[large_run] if key==prosody_run else root
 def recordings(manifest,tag):
  if key not in (large_run,prosody_run) or not (reference_root/manifest).is_file():return {}
  return {(src['number'],src['id']):src['saved']
          for src in json.loads((reference_root/manifest).read_bytes())
          if (reference_root/f"{src['number']}-{tag}.wav").is_file()}
 originals=recordings('originals.json','original')
 reconstructed=recordings('reconstructions.json','mimi')
 panel=[]
 for i in reversed(d.get('available',[])):
  file=root/f'view{i}.json'
  if not file.exists():continue
  rows=json.loads(file.read_bytes())
  if key==prosody_run:
   panel.append(dict(step=steps*i,round=i,clips=[dict(id=r['id'],number=r['num'],text=r['text'],speaker=r['speaker'],variants=r['saved'],reference=originals.get((r['num'],r['id'])),mimi=reconstructed.get((r['num'],r['id']))) for r in rows]))
   melody=root/'melody-results.json'
   if i==2 and melody.is_file():
    matches=json.loads(melody.read_bytes())
    for clip in panel[-1]['clips']:
     clip['pitchTest']={r['variant']:r for r in matches if r['clip']==clip['number'] and r['id']==clip['id']}
   draws=root/('cat-audio.json' if i==2 else f'cat-audio-r{i}.json')
   if draws.is_file():
    samples=json.loads(draws.read_bytes())
    for clip in panel[-1]['clips']:
     clip['pitchDraws']={r['variant']:{k:r[k] for k in ('correlation','spread','saved','cer')} for r in samples if r['clip']==clip['number'] and r['id']==clip['id']}
   continue
  panel.append(dict(step=steps*i,round=i,clips=[dict(id=r['id'],number=r['num'],text=r['text'],speaker=r.get('speaker','Speaker '+str(r['voice']+1)) if full else 'spk_0003',saved=r['saved'][f's{i}-aligned' if key==large_run else f's{i}-text'],mimi=reconstructed.get((r['num'],r['id'])),reference=originals.get((r['num'],r['id'])) if key==large_run else r['saved'].get('ref'),plain=r['saved'].get(f's{i}-plain'),aligned=r['saved'].get(f's{i}-aligned')) for r in rows]))
 if key==prosody_run and (root/'pair5.json').is_file():
  pair=json.loads((root/'pair5.json').read_bytes())
  scores=json.loads((root/'pair5-cer.json').read_bytes()) if (root/'pair5-cer.json').is_file() else {}
  original_scores=json.loads((root/'cat-cer.json').read_bytes()) if (root/'cat-cer.json').is_file() else {}
  names=('predicted-sampled','draw5')
  if len(pair)==4 and all(set(r['saved'])==set(names) for r in pair):
   items=[]
   for r in pair:
    scores_for_clip={}
    for name in names:
     score=scores.get(f"{r['num']}-5-{name}.wav",{})
     if score.get('id')==r['id']:scores_for_clip[name]=score['cer']
    reference=originals.get((r['num'],r['id']))
    source=original_scores.get(f"{r['num']}-original.wav",{})
    if reference and source.get('id')==r['id']:scores_for_clip['original']=source.get('cer')
    items.append(dict(id=r['id'],number=r['num'],text=r['text'],speaker=r['speaker'],variants=r['saved'],scores=scores_for_clip,reference=reference))
   panel.append(dict(step=steps*5,round=5,pair=True,clips=items))
   panel.sort(key=lambda v:v['round'],reverse=True)
 hw=json.loads((root/'hardware.json').read_bytes()) if (root/'hardware.json').is_file() else []
 last=hw[-1] if hw and abs(hw[-1][0]-ts)<75 else [0,None,None]
 return dict(summary=summary,text=text,points=points,validations=[[z[0],z[3]] for z in points if z[3] is not None],evaluation_steps=[i*steps for i in range(1,rounds+1)],panels=panel,best=d.get('best'),batchLoss=s.get('loss'),cpu=last[1],gpu=last[2],hardware=hw,early=d.get('stop',False))

def respond(web,url):
 if url in ('/api/syspin-prosody-training','/api/run/'+prosody_run):
  y=feed(prosody_run)
  if not y:return web.send_error(404)
  return web.reply(json.dumps(y['points'] if url.startswith('/api/run/') else y,allow_nan=False).encode(),'application/json')
 match=re.fullmatch(r'/api/syspin-prosody-samples/(5-(?:predicted-sampled|draw5)|[24]-draw[1-5]|2-x(?:2|3|context)|(?:[2-4]|[6-9]|10)-(?:predicted|pitch|energy|both)-(?:sampled|greedy))/([1-4])[.]wav',url)
 if match:
  file=base/keys[prosody_run]/f'{match[2]}-{match[1]}.wav'
  if not file.is_file():return web.send_error(404)
  return web.reply(file.read_bytes(),'audio/wav')
 large=url.startswith('/api/syspin-large-') or url=='/api/run/'+large_run
 pause=url.startswith('/api/syspin-pause-') or url=='/api/run/'+pause_run
 scheduled=large or pause or url.startswith('/api/syspin-scheduled-') or url=='/api/run/'+scheduled_run
 full=scheduled or url.startswith('/api/syspin-full-') or url=='/api/run/'+full_run
 repeat=url.startswith('/api/syspin-retry-') or url=='/api/run/syspin-dac8-rerun'
 rounds=30 if repeat else 10
 dac=repeat or url.startswith('/api/syspin-dac-') or url=='/api/run/syspin-dac8'
 steps=4683 if full else 304 if dac else 1197
 depth=url.startswith('/api/syspin-depth-') or url=='/api/run/syspin-mimi8-depth'
 nohistory=url.startswith('/api/syspin-nohistory-') or url=='/api/run/syspin-mimi8-nohistory'
 key=large_run if large else pause_run if pause else scheduled_run if scheduled else full_run if full else 'syspin-dac8-rerun' if repeat else 'syspin-dac8' if dac else 'syspin-mimi8-depth' if depth else 'syspin-mimi8-nohistory' if nohistory else 'syspin-mimi8'
 root=base/keys[key]
 url=url.replace('/api/syspin-large-','/api/syspin-').replace('/api/syspin-pause-','/api/syspin-').replace('/api/syspin-scheduled-','/api/syspin-').replace('/api/syspin-full-','/api/syspin-').replace('/api/syspin-retry-','/api/syspin-').replace('/api/syspin-dac-','/api/syspin-').replace('/api/syspin-depth-','/api/syspin-').replace('/api/syspin-nohistory-','/api/syspin-')
 if large and url=='/api/syspin-acoustics':
  file=root/'acoustics.json'
  if not file.is_file():return web.send_error(404)
  return web.reply(file.read_bytes(),'application/json')
 if url in ['/api/run/'+key,'/api/syspin-training']:
  x=feed(key)
  if not x:return web.send_error(404)
  return web.reply(json.dumps(x['points'] if url.startswith('/api/run/') else x,allow_nan=False).encode(),'application/json')
 preview=re.fullmatch(r'/api/syspin-samples/(compare-(?:[1-9]|10)-(?:aligned|text)[068])/([1-4])[.]wav',url)
 if pause and preview:
  f=root/f'{preview[1]}-{preview[2]}.wav'
  if not f.is_file():return web.send_error(404)
  return web.reply(f.read_bytes(),'audio/wav')
 clip=re.fullmatch(r'/api/syspin-samples/(original|mimi|[1-9][0-9]{2,4}(?:-plain|-aligned)?)/([1-4])[.]wav',url)
 if not clip:return web.send_error(404)
 i,_,variant=clip[1].partition('-')
 if i=='mimi' and not large:return web.send_error(404)
 if large:
  if i in ('original','mimi'):
   f=root/f'{clip[2]}-{i}.wav'
   if not f.is_file():return web.send_error(404)
   return web.reply(f.read_bytes(),'audio/wav')
  if variant or not (root/f'view{int(i)//steps}.json').is_file():return web.send_error(404)
  variant='aligned'
 elif variant and not pause:return web.send_error(404)
 if i!='original' and int(i) not in range(steps,rounds*steps+1,steps):return web.send_error(404)
 tag='ref' if i=='original' else f'{int(i)//steps}-{variant or "text"}'
 f=root/f'{clip[2]}-{tag}.wav'
 if not f.is_file():return web.send_error(404)
 return web.reply(f.read_bytes(),'audio/wav')
