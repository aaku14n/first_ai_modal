"""Phone timing inside word-aligned Mimi frames. One tick is 10 ms."""
import math

import torch
from torch import nn

from .word_clock import WordClock

TICKS = 8


def normalize_ticks(ticks, minimum):
    """Move time only inside a word, borrowing from the nearest eligible phone."""
    if (type(minimum) is not int or minimum < 1 or not ticks
            or any(type(v) is not int or v < 1 for v in ticks)
            or sum(ticks) < len(ticks)*minimum):
        raise ValueError("Infeasible phoneme duration floor")
    result = list(ticks)
    for i in range(len(result)):
        while result[i] < minimum:
            donors = (j for j, d in enumerate(result) if d > minimum)
            j = min(donors, key=lambda j: (abs(i-j), -result[j], j))
            n = min(minimum-result[i], result[j]-minimum)
            result[j] -= n
            result[i] += n
    return result


def allocate(scores, frames, minimum=1):
    """Quantize positive relative phone durations without losing short phones."""
    size = len(scores)
    budget = frames * TICKS
    if not size or size > budget or not all(math.isfinite(v) for v in scores):
        raise ValueError("Invalid phoneme duration budget")
    peak = max(scores)
    weights = [math.exp(x - peak) for x in scores]
    # The prediction is log duration in ticks. Reserve one tick per phone.
    extra = [max(0, math.exp(min(x, 10))-1) for x in scores]
    if sum(extra) > 0:
        weights = extra
    scale = (budget - size) / sum(weights)
    quotas = [v * scale for v in weights]
    ticks = [1 + int(v) for v in quotas]
    for i in sorted(range(size), key=lambda i: ticks[i] - quotas[i])[:budget-sum(ticks)]:
        ticks[i] += 1
    return normalize_ticks(ticks, minimum)


def duration_weights(ticks, peaks, target):
    """Down-weight uncertain durations only. Keep a 10% floor, full weight from 0.5."""
    if peaks is None:
        return (target > 0).to(target.dtype)
    result = []
    for durations, scores in zip(ticks, peaks, strict=True):
        row = []
        for ds, qs in zip(durations, scores, strict=True):
            for _, q in zip(ds, qs, strict=True):
                if type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q <= 1:
                    raise ValueError("Invalid phoneme peak")
                row.append(max(.1, min(1., 2*q)))
        result.append(row + [0.] * (target.shape[1]-len(row)))
    return target.new_tensor(result)


class PhoneClock(WordClock):
    def __init__(self, width, heads, minimum=1):
        super().__init__(width, heads)
        self.minimum = minimum
        self.phone_duration = nn.Sequential(nn.Linear(width*2, 96), nn.GELU(), nn.Linear(96, 1))

    def predict(self, pooled, keys, owners):
        word = pooled.gather(1, owners.clamp_min(0).unsqueeze(-1).expand_as(keys))
        return self.phone_duration(torch.cat((keys, word), -1)).squeeze(-1) + math.log(8)

    def timed_plan(self, pooled, keys, owners, counts, ticks):
        """Expose just overlapping phones, including both sides of a transition."""
        if ticks is None or len(ticks) != len(counts):
            raise ValueError("Missing per-phoneme durations")
        flat = []
        for n, row, ids in zip(counts, ticks, owners.tolist(), strict=True):
            if len(row) != len(n):
                raise ValueError("Missing word in phone alignment")
            spans = []
            for i, (frames, ds) in enumerate(zip(n, row, strict=True)):
                if len(ds) != ids.count(i) or not ds or any(type(d) is not int or d < 1 for d in ds):
                    raise ValueError("Expected a positive tick count for each phoneme")
                if sum(ds) != frames*TICKS:
                    raise ValueError("Phoneme durations must fill the word window")
                spans.extend(ds)
            if len(spans) != sum(k >= 0 for k in ids):
                raise ValueError("Unexpected trailing tokens")
            flat.append(spans + [0]*(len(ids)-len(spans)))
        target = keys.new_tensor(flat)
        ends = target.cumsum(1)[:, None, :]
        starts = ends - target[:, None, :]
        frame = torch.arange(max(map(sum, counts))+1,device=keys.device,dtype=keys.dtype)[None,:,None]
        # EOS and padded queries reuse the final frame so attention remains finite.
        start = torch.minimum(frame, keys.new_tensor([sum(c)-1 for c in counts])[:,None,None])*TICKS
        overlap = (torch.minimum(ends, start+TICKS) - torch.maximum(starts, start)).clamp_min(0)
        mask = (overlap == 0).repeat_interleave(self.heads, dim=0)
        word_hint, _ = super().plan(pooled, counts, owners)
        hint = word_hint + torch.bmm(overlap/TICKS, keys)
        return hint, mask, target

    def train_plan(self, pooled, estimate, counts, targets, owners, keys, ticks, peaks=None):
        _, _, word_loss = super().supervised(pooled, estimate, counts, targets, owners)
        if self.training and self.minimum > 1 and ticks is not None:
            ticks = [[normalize_ticks(ds, self.minimum) for ds in row] for row in ticks]
        hint, mask, target = self.timed_plan(pooled, keys, owners, counts, ticks)
        errors = (self.predict(pooled, keys, owners) - target.clamp_min(1).log()).square()
        weights = duration_weights(ticks, peaks, target)
        phone_loss = (errors * weights).sum() / weights.sum()
        return hint, mask, word_loss + phone_loss

    def infer_plan(self, pooled, keys, owners, counts, limit):
        scores = self.predict(pooled, keys, owners)[0].tolist()
        ids = owners[0].tolist()
        ticks = []
        for i, n in enumerate(counts):
            values = [v for v, idx in zip(scores, ids, strict=True) if idx == i]
            counts[i] = max(n, math.ceil(len(values)*self.minimum/TICKS))
            ticks.append(allocate(values, counts[i], self.minimum))
        if sum(counts) > limit:
            raise ValueError("Phone plan exceeds the audio frame limit")
        hint, mask, _ = self.timed_plan(pooled, keys, owners, [counts], [ticks])
        return hint, mask, ticks
