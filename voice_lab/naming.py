"""Stable user-facing batch names, independent of staging paths."""
import re
def folder(name):
 m=re.fullmatch(r'([a-z0-9-]+)-(batch-\d{4})',name)
 if m:return m[2]+'-'+m[1]
 if not re.fullmatch('batch-[0-9]{4}-[a-z0-9-]+',name):raise ValueError('Invalid batch')
 return name
def object_key(name,kind='audio'):
 n=folder(name)
 if kind not in ('audio','transcripts','annotations','mimi-8','encodec-12k'):raise ValueError('Unknown artifact')
 return 'audio/hindi/'+n+'/'+n[:10]+('' if kind=='audio' else '-'+kind)+n[10:]+'.zip'
