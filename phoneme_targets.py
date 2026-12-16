"""Estimate phone boundaries inside the existing Hindi word windows.

Fit a small local CTC aligner on training audio only. Alignment peaks are
estimates, not confidence-calibrated or manually verified phonetic boundaries.
"""
import csv
import hashlib
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
import torchaudio

from phoneme_data import D, read, write
from scratch_align_grid import path_for

OUT = D / "phone-timing-100"
SEED = 314159


def segment(logp, ids):
    # path_for returns centers in units of two ticks (original stride-2 model).
    centers, peaks = path_for(logp, ids)
    centers /= 2
    # Bin i has center i+0.5. Blanks between peaks are split at the midpoint.
    cuts = np.floor((centers[1:] + centers[:-1]) / 2 + 1).astype(int)
    ticks = np.diff(np.r_[0, cuts, len(logp)])
    if min(ticks) < 1 or sum(ticks) != len(logp):
        raise ValueError("Incomplete phone alignment")
    return ticks.tolist(), peaks.tolist()


def features(data, train_root=None):
    mel = torchaudio.transforms.MelSpectrogram(sample_rate=24000, n_fft=1024,
        hop_length=240, win_length=720, n_mels=64, f_min=40, f_max=10000)
    lookup = {s:i+1 for i,s in enumerate(data['inventory'])}
    for r in data['rows']:
        base = (train_root or Path('inputs/rasa-v1')) if r['split']=='train' else D.parent/'rasa-phone-data'
        path = base / 'audio' / (r['clip_id']+'.flac')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['audio_sha256']:
            raise ValueError(r['clip_id'])
        wave,sr = sf.read(path,dtype='float32')
        end = r['frames']*1920
        assert sr==24000 and 0<=end-len(wave)<1920
        signal = F.pad(torch.from_numpy(wave),(0,end-len(wave)))
        x = mel(signal[120:]).T.clamp_min(1e-6).log()
        x = (x-x.mean(0))/(x.std(0)+.1)
        start=0
        for j,(n,ph) in enumerate(zip(r['word_frames'],r['phones'],strict=True)):
            labels=torch.tensor([lookup[p] for p in ph])
            assert len(ph)+sum(a==b for a,b in zip(ph,ph[1:]))<=8*n
            yield r,j,x[start:start+8*n],labels
            start+=8*n
        assert start==len(x)


def batches(items):
    for i in range(0,len(items),96):
        batch=items[i:i+96]
        xs=[q[2] for q in batch]
        padded=nn.utils.rnn.pad_sequence(xs,batch_first=True)
        yield batch,padded.transpose(1,2)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    data=read(D/'manifest.json')
    candidates=[r for r in data['rows'] if r['split']=='train']
    required={'HIN_M_WIKI_00026','HIN_M_WIKI_01653','HIN_M_WIKI_02449'}
    chosen=[r for r in candidates if r['clip_id'] in required]
    remaining=[r for r in candidates if r not in chosen]
    rng.shuffle(remaining)
    def vocab(rows):
        return {p for r in rows for seq in r['phones'] for p in seq}
    while missing:=set(data['inventory'])-vocab(chosen):
        r=max(remaining,key=lambda x:len(vocab([x])&missing))
        chosen.append(r)
        remaining.remove(r)
    chosen+=remaining[:100-len(chosen)]
    assert len(chosen)==100 and len({r['audio_sha256'] for r in chosen})==100
    data['rows']=chosen+[r for r in data['rows'] if r['split']=='validation']
    print('Selected',len(chosen),'train, validation',len(data['rows'])-len(chosen),'phones',len(vocab(chosen)),flush=True)
    fit_alignment(data,rng,OUT,D/'manifest.json')


def fit_alignment(data,rng,output,source,train_root=None,keep_validation=False):
    rows=[r for r in data['rows'] if r['split']=='train'] if keep_validation else data['rows']
    if any('phone_ticks' in r or 'phone_peaks' in r for r in rows):
        raise ValueError('Alignment must start from fresh word windows')
    items=list(features(dict(data,rows=rows),train_root))
    train=[q for q in items if q[0]['split']=='train']
    net=nn.Sequential(nn.Conv1d(64,96,5,padding=2),nn.GELU(),
        nn.Conv1d(96,128,5,padding=2),nn.GELU(),
        nn.Conv1d(128,128,5,padding=2),nn.GELU(),
        nn.Conv1d(128,len(data['inventory'])+1,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for epoch in range(1,31):
        rng.shuffle(train)
        train.sort(key=lambda entry:len(entry[2])//24)
        groups=list(batches(train))
        rng.shuffle(groups)
        losses=[]
        for group,xb in groups:
            out=net(F.pad(xb,(0,8)))[:,:,:xb.shape[-1]].permute(2,0,1).log_softmax(-1)
            y=[q[3] for q in group]
            loss=F.ctc_loss(out,torch.cat(y),[len(q[2]) for q in group],list(map(len,y)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        if epoch==1 or epoch%5==0:
            print('CTC alignment',epoch,round(np.mean(losses),4),flush=True)

    net.eval()
    records=[]
    with torch.inference_mode():
        for group,x in batches(items):
            # Explicit right margin keeps convolution padding consistent across batches.
            scores=net(F.pad(x,(0,8))).transpose(1,2).log_softmax(-1).numpy()
            for (row,j,word,ids),score in zip(group,scores,strict=True):
                times,quality=segment(score[:len(word)],ids.numpy())
                row.setdefault('phone_ticks',[]).append(times)
                row.setdefault('phone_peaks',[]).append(quality)
                start=sum(row['word_frames'][:j])*8
                for k,(p,d,q) in enumerate(zip(row['phones'][j],times,quality,strict=True)):
                    records.append([row['clip_id'],row['split'],j+1,row['text'].split()[j],k+1,
                        p,start*10,(start+d)*10,round(q,5),q<.5])
                    start+=d
                assert start==sum(row['word_frames'][:j+1])*8
    if keep_validation:
        for row in data['rows']:
            if row['split']!='validation':
                continue
            start=0
            for j,(ph,ds,qs) in enumerate(zip(row['phones'],row['phone_ticks'],row['phone_peaks'],strict=True)):
                for k,(p,d,q) in enumerate(zip(ph,ds,qs,strict=True)):
                    records.append([row['clip_id'],row['split'],j+1,row['text'].split()[j],k+1,
                        p,start*10,(start+d)*10,round(q,5),q<.5])
                    start+=d
    output.mkdir(exist_ok=True)
    data['alignment']=dict(method='CTC within fixed word windows',tick_ms=10,seed=SEED,
        fit_split='train',human_verified=False,source_hash=hashlib.sha256(source.read_bytes()).hexdigest())
    if keep_validation:data['alignment']['validation']='unchanged from original pilot'
    write(output/'manifest.json',data)
    with (output/'phone-times.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['clip','split','word_index','word','phone_index','ipa','start_ms','end_ms','ctc_peak','peak_below_0.5'])
        w.writerows(sorted(records,key=lambda r:r[0]!='HIN_M_WIKI_00026'))
    for split in ['train','validation']:
        part=[r for r in records if r[1]==split]
        print(split,len(part),'phonemes, peaks < 0.5',sum(r[-1] for r in part))

if __name__=='__main__':
    main()
