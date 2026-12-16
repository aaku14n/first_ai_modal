"""Soft supervision on aligned phone occurrences. Only the training loss sees targets."""
import json

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .prepare import BASE, EXTRA
from .word_guide import FRAME


def weight(epoch):
    if epoch < 1:
        raise ValueError("rounds start at 1")
    return min(1., max(0., (10 - epoch) / 5.))


def targets(groups, timing, samples):
    """Fraction of each 80 ms occupied by each token. Leave spaces, gaps and pad empty."""
    gaps = timing['gaps']
    assert len(gaps) == len(groups)+1 and min(gaps) >= 0
    t = col = 0
    spans, columns = [], []
    for gap, durations, phones in zip(gaps[:-1], timing['samples'], groups, strict=True):
        assert len(phones) == len(durations) and min(durations) > 0
        t += gap
        for size in durations:
            spans.append((t, t + size))
            columns.append(col)
            col += 1
            t += size
        col += 1
    assert t + gaps[-1] == samples
    left, right = np.array(spans).T
    start = np.arange((samples + FRAME - 1) // FRAME)[:, None] * FRAME
    overlap = np.maximum(0, np.minimum(start + FRAME, right) - np.maximum(start, left))
    assert np.array_equal(overlap.sum(0), right - left)
    assert overlap.sum(1).max() <= FRAME
    assert overlap.sum() + sum(gaps) == samples
    out = np.zeros((len(start), col), dtype=np.float32)
    out[:, columns] = overlap / FRAME
    return torch.from_numpy(out)


def load_guides(items, names, vocab, counts):
    pilot = json.loads((BASE / "bundle/pilot.json").read_text())
    timed = {r["clip_id"]: r for r in pilot["rows"]}
    extra = next(r for r in json.loads((BASE / "sentence-ctc.json").read_text())["rows"]
                 if r["clip_id"] == EXTRA)
    result = {}
    for name in names:
        x, y = items[name]
        r = extra if name == EXTRA else timed[name]
        assert r["split"] == "train"
        if name == EXTRA:
            # This clip failed the older 20 ms minimum. Retain its raw CTC boundaries.
            groups = r["phones"]
            ds = np.diff([0, *r['ctc_ends_samples']])
            cuts = np.cumsum(list(map(len, groups)))[:-1]
            timing = dict(samples=[a.tolist() for a in np.split(ds, cuts)], gaps=[0]*(len(groups)+1))
        else:
            groups = [pilot["lexicon"][w] for w in r["text"].split()]
            timing = r['timing']
        assert x.tolist() == [vocab[p] for word in groups for p in [*word, " "]]
        values = targets(groups, timing, counts[name])
        assert values.shape == (len(y), len(x))
        result[name] = values
    return result


def pack(guides, names, device):
    width = max(guides[k].size(1) for k in names)
    return pad_sequence([torch.nn.functional.pad(guides[k], (0, width-guides[k].size(1)))
                         for k in names], batch_first=True).to(device)


def loss(att, targets):
    mean = att.mean(1)
    denom = targets.sum((1,2)).clamp_min(1e-7)
    # Unnormalized occupancy downweights frames containing non-speech.
    ce = -(mean.clamp_min(1e-7).log() * targets).sum((1,2)) / denom
    support = (mean.detach() * (targets > 0)).sum(-1)
    mass = (support * targets.sum(-1)).sum(1) / denom
    return ce.mean(), mass.mean()


def generated_heads(att, guide):
    """Post-generation only, no warping. Missing speech scores zero per reference frame."""
    n = min(att.size(1), guide.size(0))
    support = (att[:, :n] * (guide[:n] > 0)).sum(-1)
    return (support * guide[:n].sum(-1)).sum(1) / guide.sum()
