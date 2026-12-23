from syshost import pod,p,host,remote,R
from pathlib import Path
import sys,json,hashlib,base64,zlib,time
from r2client import client,bucket
folder=Path(__file__).resolve().parent
def run(s):
 assert pod()['status']=='RUNNING'
 return remote([],'''d=Path('/workspace/try32-prosody8')
d.mkdir(exist_ok=True);os.chdir(d)
'''+s)
