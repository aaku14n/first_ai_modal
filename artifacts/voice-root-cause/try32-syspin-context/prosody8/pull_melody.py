from control import run,folder
import json,base64,zlib,hashlib,sys
mode=sys.argv[1]
assert mode in ['base','rich']
z=run("""import hashlib
os.chdir(d/'run')
names="""+repr((['stats','1','2','3','4'] if mode=='base' else ['rich','new1','new2','new3','new4']))+"""
out={}
for name in names:
 f=Path('melody-'+name+'.json')
 if f.is_file():
  b=f.read_bytes()
  out[name]=[hashlib.sha256(b).hexdigest(),base64.b64encode(zlib.compress(b)).decode()]
send([out,Path('"""+('melody' if mode=='base' else 'richer')+""".log').read_text().splitlines()[-8:]])""")
print(z[1])
for k,(sha,blob) in z[0].items():
 b=zlib.decompress(base64.b64decode(blob))
 assert hashlib.sha256(b).hexdigest()==sha
 (folder/f'melody-{k}.json').write_bytes(b)
print('Transferred',list(z[0]))
if mode=='base':
 import numpy as np
 rows=json.loads((folder/'melody-stats.json').read_bytes())
 print('count>=.6',sum(r['corr']>=.6 for r in rows),'median ratio',np.median([r['ratio'] for r in rows]))
 print('first four',[(round(r['corr'],2),round(r['ratio'],2)) for r in rows[:4]])
 samples=json.loads((folder/'view2.json').read_bytes())
 for i,r in enumerate(samples,1):
  if str(i) in z[0]:
   c=json.loads((folder/f'melody-{i}.json').read_bytes())
   assert c['id']==r['id']
   print(i,'equal base ids',np.mean(np.array(r['runs']['predicted-sampled']['codes'])==c['cases']['1']))
