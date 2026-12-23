"""Measure matched-time audio from the held-out prompts. Runs locally after rendering."""
from pathlib import Path
import sys, json, csv
import numpy as np
import soundfile as sf
sys.path.insert(0, 'artifacts/e12-launch/pitch-tools')
import parselmouth as pm

def tracks(path, n):
    x,sr=sf.read(path)
    assert sr==24000 and n<=len(x)<n+1920 and x.ndim==1
    x=x[:n]
    sound=pm.Sound(x,sampling_frequency=sr)
    pitch=sound.to_pitch(.01,65,500)
    f=pitch.selected_array['frequency']
    harm=sound.to_harmonicity_cc(.01,65)
    h=np.interp(pitch.xs(),harm.xs(),harm.values[0])
    h=h[(h>-100)&(f>0)]
    # Relative 20 ms levels on common timestamps remove constant player gain.
    frames=x[:(n//480)*480].reshape(-1,480)
    level=10*np.log10(np.maximum(1e-6,np.mean(frames**2,axis=1)/max(1e-12,np.mean(x*x))))
    return f,level,h

def median(x):
    return round(float(np.median(x)),3) if x.size else None

def measure(source,target,codes):
    f0,e0,_=source
    f,e,h=target
    both=(f0>0)&(f>0)
    audible=e0>-35
    codes=np.asarray(codes)
    match=codes[1:]==codes[:-1]
    return dict(voiced_points=int(both.sum()),pitch_error_semitones=median(np.abs(12*np.log2(f[both]/f0[both]))),
                voicing_mismatch_pct=round(100*float(np.mean((f0>0)!=(f>0))),2),
                level_error_db=median(np.abs(e[audible]-e0[audible])),harmonicity_db=median(h),
                repeated_ids_pct=round(100*float(match.mean()),3),
                repeated_frames_pct=round(100*float(match.all(1).mean()),3))

def compare(root,rd):
    orig=root.parent/'large8'
    labels=json.loads((orig/'phone-targets.json').read_bytes())
    rows=json.loads((root/f'view{rd}.json').read_bytes())
    table=[]
    for clip,label in zip(rows,labels,strict=True):
        assert clip['id']==label['id']
        i,n=clip['num'],label['samples']
        ref=tracks(orig/f'{i}-original.wav',n)
        for tag in ['mimi',*clip['runs']]:
            path=orig/f'{i}-mimi.wav' if tag=='mimi' else root/f'{i}-{rd}-{tag}.wav'
            codes=clip['ref'] if tag=='mimi' else clip['runs'][tag]['codes']
            table.append(dict(round=rd,clip=i,id=clip['id'],condition=tag,**measure(ref,tracks(path,n),codes)))
    dest=root/f'comparison-r{rd}.csv'
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)
    tmp.replace(dest)
    return table
if __name__=='__main__':
    print('Acoustic measurements',len(compare(Path(__file__).resolve().parent,int(sys.argv[1]))))
