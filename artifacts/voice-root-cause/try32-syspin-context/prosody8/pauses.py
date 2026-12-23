"""Timing for interior word boundaries. All durations are in 24 kHz samples."""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F

MIN_PAUSE = 1920
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097f]+")

def punctuation(text, tokens):
    tags = [0] * len(tokens)
    gaps = [i for i, code in enumerate(tokens) if code == 1]
    words = list(WORD.finditer(text))
    # Never guess where punctuation belongs after a tokenization mismatch.
    if len(words) + 1 != len(gaps):
        return tags
    for n, (word, nxt) in enumerate(zip(words, words[1:]), 1):
        sep = text[word.end():nxt.start()]
        tags[gaps[n]] = (2 if re.search(r"[.।॥!?…]", sep) else
                         1 if re.search(r"[,;:،，—–-]", sep) else 0)
    return tags

def interior(tokens):
    gap = tokens.eq(1)
    gap[:, 0] = False
    gap[:, -1] = False
    return gap & tokens.roll(1, 1).gt(1) & tokens.roll(-1, 1).gt(1)

class PauseHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.marks = nn.Embedding(3, 16, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(width+16, 96), nn.GELU(), nn.Linear(96, 2))
        self.register_buffer('cutoff', torch.tensor(.5))

    def forward(self, memory, marks):
        out = self.net(torch.cat((memory, self.marks(marks)), -1)).float()
        # Log duration relative to 240 ms, only supervised on actual pauses.
        return out[..., 0], out[..., 1] + math.log(24)

    def apply_timing(self, tokens, base, pred):
        score, log_length = pred
        ticks = log_length.clamp(math.log(8), math.log(150)).exp().round().long()
        duration = torch.where(score.sigmoid() >= self.cutoff, ticks*240, base.clamp_max(7*240))
        return torch.where(interior(tokens), duration, base)

def pause_loss(tokens, durations, conf, pred):
    score, log_length = pred
    valid = interior(tokens) & conf.gt(0)
    yes = durations.ge(MIN_PAUSE)
    pos = valid & yes
    cls = F.binary_cross_entropy_with_logits(score, yes.float(), reduction='none')
    reg = F.smooth_l1_loss(log_length, (durations.float()/240).clamp_min(1).log(), reduction='none')
    return (cls*valid).sum()/valid.sum().clamp_min(1) + (reg*pos).sum()/pos.sum().clamp_min(1)

def counts(tokens, actual, predicted, conf):
    valid = interior(tokens) & conf.gt(0)
    ref, hyp = valid & actual.ge(MIN_PAUSE), valid & predicted.ge(MIN_PAUSE)
    return torch.stack([ref.sum(),hyp.sum(),(ref&hyp).sum(),(valid*actual).sum(),
                        (valid*predicted).sum(),actual.sum(),predicted.sum(),
                        (valid*(actual-predicted).abs()).sum(),valid.sum()])

def summarize(c):
    ref,hyp,hits,gap,pgap,total,ptotal,abs_err,n = c.tolist()
    return dict(reference=ref,predicted=hyp,hits=hits,recall=hits/max(ref,1),
                precision=hits/max(hyp,1),f1=2*hits/max(ref+hyp,1),
                gap_sec=gap/24000,pred_gap_sec=pgap/24000,
                duration_ratio=ptotal/max(total,1),mae_ms=abs_err/max(n,1)/24)
