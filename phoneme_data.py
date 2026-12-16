"""Hindi neutral pilot. No training or writing to the source corpus here."""
import json
from pathlib import Path
import numpy as np
from streaming_tts.hindi_phones import phones
from streaming_tts.monitoring import normalized

B=Path("artifacts/live/rasa-styles")
V=Path("artifacts/live/rasa-phone-data")
D=Path("artifacts/live/rasa-neutral-phones")
STYLES=('WIKI','INDIC')
def read(p):return json.loads(p.read_text())
def write(p,data):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False))
    tmp.replace(p)

def validation_frames(r,n):
    result=read(V/'align'/(r['clip_id']+'.json'))
    spans=[]
    for item in result['words']:
        words=normalized(item['word']).split()
        for j,w in enumerate(words):
            a=item['start']; step=(item['end']-a)/len(words)
            spans.append((w,a+j*step,a+(j+1)*step))
    if [w for w,a,b in spans]!=r['text'].split():raise ValueError('Word mismatch '+r['clip_id'])
    edges=[0]
    for i,(left,right) in enumerate(zip(spans,spans[1:]),1):
        midpoint=round((left[2]+right[1])/.16)
        edges.append(min(n-len(spans)+i,max(edges[-1]+1,midpoint)))
    return np.diff(edges+[n]).tolist()

def prepare(require_timings=True):
    src=read(B/'manifest.json')
    train={r['clip_id']:r for r in src['rows']}
    rows=[]
    for r in map(json.loads,open('inputs/rasa-v1/manifest.jsonl')):
        if r['style'] not in STYLES:continue
        k=r['clip_id']; t=normalized(r['text'])
        item=dict(clip_id=k,text=t,style=r['style'],style_id=src['styles'].index(r['style']),split=r['split'],
            audio_sha256=r['audio_sha256'],phones=[list(phones(w)) for w in t.split()])
        code=(B if r['split']=='train' else V)/'tokens'/(k+'.npy')
        c=np.load(code,allow_pickle=False)
        n=len(c)
        assert c.shape==(n,8) and c.min()>=0 and c.max()<2048 and n<=300
        if r['split']=='train':
            assert train[k]['text']==t and train[k]['audio_sha256']==r['audio_sha256']
            item['word_frames']=train[k]['word_frames']
        elif require_timings or (V/'align'/(k+'.json')).exists():
            item['word_frames']=validation_frames(item,n)
        if 'word_frames' in item:
            assert len(item['word_frames'])==len(t.split()) and min(item['word_frames'])>0 and sum(item['word_frames'])==n
        item.update(codes=str(code),frames=n)
        rows.append(item)
    a,b=([r for r in rows if r['split']==split] for split in ('train','validation'))
    assert (len(a),len(b))==(201,23)
    for field in ('clip_id','audio_sha256','text'):
        assert not {r[field] for r in a}&{r[field] for r in b}
    inventory=sorted({p for r in a for word in r['phones'] for p in word})
    assert all(p in inventory for r in b for word in r['phones'] for p in word)
    prompts=['आज का दिन अच्छा है','मुझे ये बात अच्छी लगी','मुझे यह बात पसंद है']
    corpus=[normalized(r['text']) for r in src['rows']]
    assert all(all(t not in s for s in corpus) for t in prompts)
    assert all(p in inventory for t in prompts for w in t.split() for p in phones(w))
    table=dict(frontend='hi_phones_v1',engine='espeakng-loader==0.2.4',inventory=inventory,styles=src['styles'],prompts=prompts,rows=rows)
    D.mkdir(exist_ok=True)
    write(D/('manifest.json' if require_timings else 'pronunciations.json'),table)
    print('Train',len(a),'Validation',len(b),'timings ready',sum('word_frames' in r for r in b),'phones',len(inventory))
    return table
if __name__=='__main__':
    import sys
    prepare('--preview' not in sys.argv)

def export_words(table):
    import csv
    dest=D/'word-annotations.csv'
    temp=dest.with_suffix('.part')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['clip_id','split','style','word_index','word','phonemes_ipa','start_ms','end_ms','mimi_frames','timing_source'])
        for r in sorted(table['rows'],key=lambda r:r['clip_id']!='HIN_M_WIKI_00026'):
            start=0
            for j,(word,ph) in enumerate(zip(r['text'].split(),r['phones'],strict=True),1):
                n=r['word_frames'][j-1] if 'word_frames' in r else None
                w.writerow([r['clip_id'],r['split'],r['style'],j,word,' '.join(ph),start*80 if n else None,(start+n)*80 if n else None,n,'estimated word allocation' if n else 'pending'])
                start+=n or 0
    temp.replace(dest)
