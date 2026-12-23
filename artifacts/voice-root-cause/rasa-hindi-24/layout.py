import re,json,gzip,collections,os
from pathlib import Path
home=Path(__file__).resolve().parent
manifest=next(Path('artifacts/multispeaker-v3').glob('production-*/move-training-ready/destination-manifest.json.gz'))
old=json.loads(gzip.decompress(manifest.read_bytes()))
kinds=collections.defaultdict(set)
for x in old:kinds[x['batch']].add(('syspin' if str(x['source']).lower().startswith('syspin') else 'studio',x['gender_id']))
def label(i):
 if kinds[i]=={('syspin',1)}:return 'syspin-female'
 if kinds[i]=={('syspin',2)}:return 'syspin-male'
 assert all(x[0]=='studio' for x in kinds[i])
 return 'studio-mixed' if ('studio',2) in kinds[i] else 'studio-female-and-unassigned'
studio='datasets/studio/hindi/hindi-v3-'+manifest.parents[1].name.split('-')[1]+'/'
rasa='datasets/rasa/hindi/v1-632f55c7ac59/'
def newname(key):
 if key.startswith(studio):rel=key[len(studio):];src=None
 elif key.startswith(rasa):
  rel=key[len(rasa):]
  if rel=='index.json':return 'audio/hindi/metadata/rasa-index.json'
  m=re.fullmatch(r'train/rasa_hi_(male|female)/(.+)',rel);assert m
  src='rasa-'+m[1];rel=m[2]
 elif key.startswith('train/'):src='indicvoices-r-mixed';rel=key[6:]
 elif key=='index.json':return 'audio/hindi/metadata/indicvoices-r-index.json'
 else:raise ValueError(key)
 if re.fullmatch(r'previews/[0-9]{2}\.wav',rel):return 'audio/hindi/previews/'+src+'/'+rel.split('/')[-1]
 m=re.fullmatch(r'(audio|transcripts|annotations|codes/mimi-8|codes/encodec-12k)/batch-(\d{4})\.zip',rel);assert m
 kind=m[1].split('/')[-1]
 return 'audio/hindi/batch-'+m[2]+'/'+(src or label(int(m[2])))+'-'+kind+'.zip'
def layout():
 remap={};types=['audio','transcripts','annotations','codes/mimi-8','codes/encodec-12k']
 for folder,n in [(studio,46),(rasa+'train/rasa_hi_male/',3),(rasa+'train/rasa_hi_female/',3)]:
  for i in range(1,n+1):
   for kind in types:
    k=folder+kind+'/batch-%04d.zip'%i;remap[k]=newname(k)
  if folder!=studio:
   for i in range(1,41):
    k=folder+'previews/%02d.wav'%i;remap[k]=newname(k)
 assert len(set(remap.values()))==len(remap)==340
 return remap
