from layout import *
def batches():
 for i in range(1,47):
  yield label(i)+'-batch-%04d'%i,i,studio,'training/studio/hindi'
 for g in ('male','female'):
  for i in range(1,4):
   yield 'rasa-'+g+'-batch-%04d'%i,i,rasa+'train/rasa_hi_'+g+'/', 'training/rasa/hindi/train/rasa_hi_'+g
 for i in range(1,14):
  yield 'indicvoices-r-mixed-batch-%04d'%i,i,'train/','indicvoices/training/ivpack/hindi/train'
def fullmap():
 result={}
 for name,i,stem,local in batches():
  for kind in ['audio','transcripts','annotations','codes/mimi-8','codes/encodec-12k']:
   rel=stem+kind+'/batch-%04d.zip'%i
   key=newname(rel) if stem=='train/' else rel
   result[key]='audio/hindi/'+name+'/'+name+('' if kind=='audio' else '-'+kind.split('/')[-1])+'.zip'
 assert len(result)==len(set(result.values()))==325
 return result
