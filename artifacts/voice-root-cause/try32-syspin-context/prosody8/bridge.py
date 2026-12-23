from control import folder,run,R
from r2client import client,bucket
from voice_lab.naming import object_key,folder as batch_folder
from paths import batches
from pathlib import Path
import sys,os,io,time,zipfile,zlib,hashlib,base64,json
os.umask(0o077)
p=folder
s=client()
orig=json.loads((R/'mimi-release.json').read_bytes())
assert orig['clips']==75649 and orig['batches']==65 and orig['split_counts']==dict(train=74918,validation=731)
src=json.loads((R/'ivcatalog.json').read_bytes())
assert src['revision']=='5f4495c91d500742a58d1be2ab07d77f73c0acf8'
def signed(k,op='get_object',extra=None):
 return s.generate_presigned_url(op,Params=dict(Bucket=bucket,Key=k,**(extra or {})),ExpiresIn=36000)
def submit(script,config,other=(),guard=''):
 files={n:(p/n).read_text() for n in [script,*other]}
 for n,data in files.items():compile(data,n,'exec')
 blob=base64.b64encode(zlib.compress(json.dumps([files,config]).encode())).decode()
 print(run("""target=d/'run';target.mkdir(exist_ok=True);os.chdir(target)
"""+guard+"""
files,cfg=json.loads(zlib.decompress(base64.b64decode((
"""+'\n'.join(repr(blob[i:i+570]) for i in range(0,len(blob),570))+"""
))))
for n,text in files.items():
 assert Path(n).name==n and n.endswith('.py')
 Path(n).write_text(text)
name="""+repr(script)+"""
with open(name[:-3]+'.log','a') as log:
 proc=subprocess.Popen([sys.executable,'-Bu',name],stdin=subprocess.PIPE,stdout=log,stderr=log,start_new_session=True)
 proc.stdin.write(json.dumps(cfg).encode());proc.stdin.close()
send(dict(worker=name,pid=proc.pid))
"""),flush=True)
