"""Soft training-only word supervision. The model sees no time input, even in round 1."""
import json

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .prepare import BASE, EXTRA

FRAME = 1920


def weight(epoch):
    if epoch < 1:
        raise ValueError("rounds start at 1")
    return min(1., max(0., (15 - epoch) / 10.))


def targets(lengths, spans, frames):
    """Map phoneme columns to words and weight rows by spoken overlap in samples."""
    n = len(lengths)
    assert len(spans) == n and n > 0 and min(lengths) > 0
    assignment = np.zeros((sum(lengths) + n, n), dtype=np.float32)
    start = last = 0
    for j, (size, (left, right)) in enumerate(zip(lengths, spans, strict=True)):
        assert last <= left < right <= frames * FRAME
        assignment[start:start + size, j] = 1
        start += size + 1  # literal space has no supervised word
        last = right
    a, b = np.array(spans).T
    t = np.arange(frames)[:, None] * FRAME
    overlap = np.clip(np.minimum(t + FRAME, b) - np.maximum(t, a), 0, FRAME)
    assert np.array_equal(overlap.sum(0), b - a)
    return torch.from_numpy(assignment), torch.from_numpy((overlap / FRAME).astype('float32'))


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
            # The 20 ms per-phone minimum failed for this one clip. Only use word ends.
            groups = r["phones"]
            ends = np.asarray(r["ctc_ends_samples"])[np.cumsum(list(map(len, groups))) - 1].tolist()
            spans = list(zip([0] + ends[:-1], ends, strict=True))
            assert ends[-1] == counts[name]
        else:
            groups = [pilot["lexicon"][w] for w in r["text"].split()]
            spans = []
            t = 0
            timing = r["timing"]
            for gap, durations, phones in zip(timing["gaps"][:-1], timing["samples"], groups, strict=True):
                assert len(phones) == len(durations)
                t += gap
                spans.append((t, t + sum(durations)))
                t = spans[-1][1]
            assert t + timing["gaps"][-1] == counts[name]
        assert x.tolist() == [vocab[p] for word in groups for p in [*word, " "]]
        result[name] = targets(list(map(len, groups)), spans, len(y))
    return result


def pack(guides, names, device):
    pairs = [guides[k] for k in names]
    width = max(a.shape[1] for a, _ in pairs)
    return tuple(pad_sequence([torch.nn.functional.pad(z, (0, width - z.size(1))) for z in col],
                              batch_first=True).to(device) for col in zip(*pairs, strict=True))


def word_loss(att, membership, overlap):
    # Average heads so individual heads can specialize. No attention masking or logit bias.
    mass = torch.bmm(att.mean(1), membership)
    denom = overlap.sum((1, 2)).clamp_min(1e-7)
    ce = -(mass.clamp_min(1e-7).log() * overlap).sum((1, 2)) / denom
    fraction = (mass.detach() * overlap).sum((1, 2)) / denom
    return ce.mean(), fraction.mean()


def generated_mass(att, guide):
    # Diagnostic only. Count missing spoken frames as zero. No duration rescaling.
    membership, overlap = guide
    n = min(att.size(1), len(overlap))
    return float(((att.mean(0)[:n] @ membership) * overlap[:n]).sum() / overlap.sum())
