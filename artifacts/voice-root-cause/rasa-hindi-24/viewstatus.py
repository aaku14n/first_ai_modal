from ops import *
import collections
result=remote([], """out={}
for directory in [Path('.'),Path('indicvoices')]:
 for key in ['normalize','recognize','align','annotate','codes','google','cache','rasa','iv','ivpack','samples','iv_audit','reclaim']:
  f=directory/(key+'.json')
  if f.is_file():out[str(f.with_suffix(''))]=json.loads(f.read_bytes())
for f in Path('indicvoices').glob('*.exit'):out[str(f)]=json.loads(f.read_bytes())
out['listen']=len(list(Path('listening').glob('*/sample.done')))
out['gpu']=subprocess.getoutput('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; df -h .|tail -1')
out['time']=time.time()
out['logs']={str(f):f.read_text()[-120:] for d in [Path(),Path('indicvoices')] for f in d.glob('*.log') if f.stem in ('samples','rasa','ivpack','mfawork','recognize','annotate','codes','google','cache','iv_queue') and f.stat().st_size and 'Traceback' in f.read_text()[-900:]}
send(out)""")
(R/'pipeline.json').write_text(json.dumps(result))
for k,v in result.items():
 if isinstance(v,dict) and 'at' in v: v.pop('flags',None);v.pop('latest',None);v['age']=int(result['time']-v.pop('at'))
print(result)
