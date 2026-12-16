"""Fit our phone CTC on complete waveforms without consulting word boundaries."""
import random
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F
from phoneme_targets import segment, SEED
from prepare_clean_phones import FINAL, read, write, digest, EXCLUDE

DEST=FINAL/'ctc-first'
SRC=FINAL/'manifest.json'

def inputs():
    d=read(SRC)
    rows=[{k:r[k] for k in ('clip_id','audio','audio_sha256','text','phones')}
          for r in d['rows'] if r['split']=='train']
    assert len(rows)==len({r['audio_sha256'] for r in rows})==98
    assert not EXCLUDE.intersection(r['clip_id'] for r in rows)
    return features(rows,d['inventory'])

def features(rows,inventory):
    spec=torchaudio.transforms.MelSpectrogram(sample_rate=24000,n_fft=1024,hop_length=240,
                win_length=720,n_mels=64,f_min=40,f_max=10000)
    lookup={p:i+1 for i,p in enumerate(inventory)}
    seq=[]
    for r in rows:
        path=Path(r['audio'])
        assert digest(path)==r['audio_sha256']
        x,s=sf.read(path,dtype='float32')
        assert s==24000 and x.ndim==1
        r['samples']=len(x)
        # Center each feature on its 10 ms interval. No Mimi frame padding.
        signal=F.pad(torch.from_numpy(x),(0,(-len(x))%240))
        f=spec(signal[120:]).T.clamp_min(1e-6).log()
        f=(f-f.mean(0))/(f.std(0)+.1)
        y=torch.tensor([lookup[p] for word in r['phones'] for p in word])
        assert len(f)==(len(x)+239)//240 and len(y)+int((y[1:]==y[:-1]).sum())<=len(f)
        seq.append((r,f,y))
    return seq,len(lookup)+1

def fit(items,n,passes=30,stop_loss=None,*,capture=None):
    torch.set_num_threads(5)
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    train=[item for item in items if item[0].get('split','train')=='train']
    assert train
    net=nn.Sequential(nn.Conv1d(64,96,5,padding=2),nn.GELU(),
        nn.Conv1d(96,128,5,padding=2),nn.GELU(),
        nn.Conv1d(128,128,5,padding=2),nn.GELU(),
        nn.Conv1d(128,n,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    history=[]
    print('Whole sentences',len(items),'phones',sum(len(y) for _,_,y in items),flush=True)
    for epoch in range(1,passes+1):
        order=sorted(train,key=lambda x:len(x[1])+rng.random()*150)
        groups=[order[j:j+5] for j in range(0,len(order),5)]
        rng.shuffle(groups)
        losses=[]
        for group in groups:
            _,xx,yy=zip(*group)
            batch=nn.utils.rnn.pad_sequence(xx,batch_first=True).transpose(1,2)
            scores=net(F.pad(batch,(0,8)))[:,:,:batch.shape[-1]].permute(2,0,1).log_softmax(-1)
            loss=F.ctc_loss(scores,torch.cat(yy),list(map(len,xx)),list(map(len,yy)))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if stop_loss is None or epoch%20==0:
            print('Alignment pass',epoch,round(history[-1],4),flush=True)
        if stop_loss is not None and history[-1]<stop_loss:break
    net.eval()
    with torch.inference_mode():
        if capture is not None:capture(net)
        for r,x,ids in items:
            logp=net(F.pad(x.T[None],(0,8)))[0,:,:len(x)].T.log_softmax(-1).numpy()
            ticks,peaks=segment(logp,ids.numpy())
            assert sum(ticks)==len(x) and len(ticks)==len(ids)
            r['ctc_ends_samples']=[min(int(t)*240,r['samples']) for t in np.cumsum(ticks)]
            r['ctc_peaks']=peaks
            assert min(np.diff([0]+r['ctc_ends_samples']))>0
    return dict(seed=SEED,history=history,fit_split='train',
        tick_ms=10,human_verified=False,rows=[r for r,_,_ in items])

def main():
    DEST.mkdir(exist_ok=True)
    result=fit(*inputs())
    result['source']=digest(SRC)
    write(DEST/'sentence-ctc.json',result)
    print('CTC timestamps saved',len(result['rows']),flush=True)

if __name__=='__main__':main()
