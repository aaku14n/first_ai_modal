"""Provisional word-span guidance. It never supervises EOS, padding or silence.

The off-span penalty uses the same bandwidth and H*T*L normalization as the
original diagonal guide. Uncertain/unlabelled frames contribute zero, without
renormalizing them into extra weight. Audio targets and audio loss are unchanged.
"""
import json, math, unicodedata
from pathlib import Path
import torch
from .data import digest


def timing_penalty(text, frames, words, *, bandwidth=.2, margin=.08, min_probability=.5):
    text=unicodedata.normalize('NFC',text.strip());length=len(text)
    if not text or frames<1 or bandwidth<=0:raise ValueError('Invalid timing target dimensions')
    penalty=torch.zeros(frames,length);mask=torch.zeros(frames,dtype=torch.bool)
    centers=(torch.arange(frames,dtype=torch.float64)+.5)*.08
    positions=torch.arange(length,dtype=torch.float64)
    previous_end=0.0;previous_char=0
    for word in words:
        start,end=float(word['start']),float(word['end']);a,b=word['char_start'],word['char_end']
        if not all(math.isfinite(x) for x in (start,end,float(word['probability']))):raise ValueError('Nonfinite word timing')
        if not 0<=a<b<=length or text[a:b]!=word['word'] or a<previous_char:raise ValueError('Word/text mapping mismatch')
        if start<previous_end-1e-5 or end<start or start<0 or end>frames*.08+.08:raise ValueError('Invalid word boundaries')
        previous_end=end;previous_char=b
        if not word.get('lexical',True) or word['probability']<min_probability:continue
        selected=(centers>=start+margin)&(centers<end-margin)
        # Distance to nearest codepoint in this word; no equal-speed assumption.
        distance=torch.maximum(a-positions,positions-(b-1)).clamp_min(0)/length
        penalty[selected]=(1-torch.exp(-distance.square()/(2*bandwidth**2))).float()
        mask|=selected
    return penalty,mask


def word_timing_loss(attentions, targets, audio_lengths, text_lengths):
    if len(targets)!=len(audio_lengths):raise ValueError('Missing timing targets')
    terms=[]
    for weights in attentions:
        for i,(t,l) in enumerate(zip(audio_lengths.tolist(),text_lengths.tolist(),strict=True)):
            penalty=targets[i]
            if penalty.shape!=(t,l):raise ValueError('Timing target shape mismatch')
            terms.append((weights[i,:,:t,:l]*penalty.to(weights)).mean())
    return torch.stack(terms).mean()


def load_training_timings(root, plan, train_rows, codes):
    source=(Path(root)/plan['word_timing_file']).resolve()
    if not source.is_relative_to(Path(root).resolve()) or digest(source)!=plan['word_timing_sha256']:
        raise ValueError('Word timing file binding mismatch')
    data=json.loads(source.read_text())
    if data['manifest_sha256']!=plan['dataset_hash']:raise ValueError('Timing dataset mismatch')
    records={r['clip_id']:r for r in data['records']}
    if len(records)!=len(data['records']):raise ValueError('Duplicate timing records')
    targets={};covered=total=clips=0
    for row in train_rows:
        r=records[row['clip_id']];text=unicodedata.normalize('NFC',row['text'].strip())
        if r['split']!='train' or r['text']!=text or r['audio_sha256']!=row['audio_sha256']:
            raise ValueError('Timing row binding mismatch')
        target,mask=timing_penalty(text,len(codes[row['clip_id']]),r['words'],bandwidth=plan['model']['guidance_bandwidth'],margin=data['boundary_margin_seconds'],min_probability=data['min_word_probability'])
        targets[row['clip_id']]=target.to(codes[row['clip_id']].device)
        covered+=int(mask.sum());total+=len(mask);clips+=bool(mask.any())
    return targets,{'timing_frame_coverage_pct':100*covered/total,'timing_clip_coverage_pct':100*clips/len(train_rows)}
