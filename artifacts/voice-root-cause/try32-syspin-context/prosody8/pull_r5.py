from control import run,folder
import time,json,hashlib,zlib,base64,sys
todo=[f'melody-r5-pair{i}.json' for i in range(1,5)]
if len(sys.argv)>1:todo=['cat-best.pt']
todo=[x for x in todo if not (folder/x).exists()]
for _ in range(65):
 if not todo:break
 res=run("""import hashlib
os.chdir(d/'run')
out={}
for name in """+repr(todo)+""":
 if Path(name).is_file():
  b=Path(name).read_bytes()
  out[name]=[hashlib.sha256(b).hexdigest(),base64.b64encode(zlib.compress(b)).decode()]
send([out,Path('render_r5.log').read_text().splitlines()[-8:]])""")
 print(res[1],flush=True)
 if any('Error' in l for l in res[1]):raise RuntimeError()
 for k,(sha,data) in res[0].items():
  b=zlib.decompress(base64.b64decode(data))
  assert k in todo and hashlib.sha256(b).hexdigest()==sha
  dest=folder/k
  dest.with_suffix('.partial').write_bytes(b)
  dest.with_suffix('.partial').replace(dest)
  print(k,len(b),flush=True);todo.remove(k)
 if todo:time.sleep(5 if len(todo)<4 else 11)
assert not todo
