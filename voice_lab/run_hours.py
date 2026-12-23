import json,time

def report(home):
 plan=json.loads((home/'training-hours.json').read_bytes())
 table=plan['timeline']
 maximum=table[-1]
 def hours(k):return round(k/86400000,6)
 result={'train':hours(maximum[1]),'scheduled':hours(maximum[2]),'validation':hours(plan['validation_samples']),'speakers':plan['voices'],'clips':plan['train'],'runs':[]}
 for name in ('qwen01','encodec01'):
  path=home/(name+'-progress.json')
  if not path.exists():continue
  p=json.loads(path.read_bytes());step=p['step']
  valid=p.get('total')==len(table)-1 and 0<=step<len(table) and p.get('seen')==table[step][0]
  phase=p['phase'];stamp=p.get('observed') or p.get('heartbeat') or path.stat().st_mtime
  if phase not in ['Complete','Trained','Error'] and time.time()-stamp>150:phase='Stale'
  r=dict(name=name,step=step,total=p.get('total'),at=stamp,status=phase,matched=valid,checkpoint=p.get('ck'))
  if valid:
   _,unique,total=table[step]
   r.update(processed=hours(unique),repeats=hours(total-unique),exposure=hours(total),left=hours(maximum[1]-unique))
  result['runs'].append(r)
 return result
