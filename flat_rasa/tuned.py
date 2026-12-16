"""Fixed-plan Wikipedia trials. E1b keeps E1's first-only history, E2b uses four streams."""

import copy
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .depth_model import PreviewModel
from .e2_model import FourBookModel
from .model import BOS, SEED, batch, groups
from .phone_guide import pack

ROUNDS = 50
UPDATES = 59 * ROUNDS
WARMUP = 300
PEAK = 3e-4
WEIGHT = 0.2
CLIP = 10.0
DECAY = 0.05
DROPOUT = 0.2
HIDE = 0.25
BUCKET = 32


def rate(step, total_updates=UPDATES):
    if not 1 <= step <= total_updates:
        raise ValueError("Outside the planned updates")
    if step <= WARMUP:
        return PEAK * step / WARMUP
    phase = (step - WARMUP) / (total_updates - WARMUP)
    return PEAK * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))


def buckets(names, epoch):
    if len(names) % 8:
        raise ValueError("Expected full batches")
    rng = random.Random(SEED + epoch)
    batches = []
    for i in range(0, len(names), BUCKET):
        bucket = list(names[i : i + BUCKET])
        rng.shuffle(bucket)
        batches.extend([bucket[j : j + 8] for j in range(0, len(bucket), 8)])
    rng.shuffle(batches)
    return batches


class MaskedHistory(nn.Module):
    """One trainable replacement vector for the whole frame after embedding."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        embed = base if isinstance(base, nn.Embedding) else base.embeddings[0]
        self.mask = nn.Parameter(torch.zeros(embed.embedding_dim))
        self.hide = None

    def forward(self, prev):
        z = self.base(prev)
        if self.training and self.hide is not None:
            z = torch.where(self.hide.unsqueeze(-1), self.mask, z)
        return z


def history_mask(y, prob=HIDE):
    # Both input and target must be present. Never hide BOS or padding.
    valid = y[:, :, 0].ne(-100)
    return (
        valid & F.pad(valid[:, :-1], (1, 0), value=False) & (torch.rand(valid.shape, device=y.device) < prob)
    )


def build(books, vocab):
    model = {8: PreviewModel, 4: FourBookModel}[books](vocab)
    if books == 8:
        model.history = MaskedHistory(model.history)
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = DROPOUT
        if isinstance(mod, nn.MultiheadAttention) and mod.dropout > 0:
            mod.dropout = DROPOUT
    return model


def history(y, books):
    if books == 8:
        return F.pad(y[:, :-1, 0].clamp_min(0), (1, 0), value=BOS)
    return F.pad(y[:, :-1].clamp_min(0), (0, 0, 1, 0), value=BOS)


@torch.inference_mode()
def focus_errors(model, items, names, guides, books):
    """Measure clamped prior and actual per-head centers with clean recorded history."""
    device = next(model.parameters()).device
    totals = torch.zeros(4, device=device)
    model.eval()
    for keys in groups(names):
        x, y = batch(items, keys, device)
        _, att = model.decode(model.encode(x), None, history(y, books), True)
        overlap = pack(guides, keys, device)
        support = overlap.sum(-1)
        pos = model.phoneme_pos
        target = (overlap * pos[:, None, :]).sum(-1) / support.clamp_min(1e-6)
        center = torch.minimum(model.center, pos.amax(1, keepdim=True))
        actual = (att * pos[:, None, None, :]).sum(-1)
        totals += torch.stack(
            [
                support.sum(),
                ((center - target).abs() * support).sum(),
                ((actual.mean(1) - target).abs() * support).sum(),
                ((actual - target[:, None, :]).abs().mean(1) * support).sum(),
            ]
        )
    return dict(
        zip(("focus_mae", "attention_mae", "head_mae"), (totals[1:] / totals[0]).tolist(), strict=True)
    )


def expanded_panels(split, selected, probes):
    def expand(names, fixed):
        rest = sorted(set(names) - set(fixed))
        return fixed + random.Random(SEED).sample(rest, 20 - len(fixed))

    return {k: expand(split[k], v) for k, v in [("train", selected), ("validation", probes)]}


@torch.inference_mode()
def expanded_codes(model, items, panels, run, n):
    """Keep the first five predictions identical to the heatmap. Batch the rest by five."""
    m = copy.deepcopy(model).cpu().eval()
    for part, prefix in [("train", "pred"), ("validation", "val")]:
        names = panels[part]
        with np.load(run / f"{prefix}-{n}.npz") as f:
            arrays = dict(f)
        for j in range(5, len(names), 5):
            keys = names[j : j + 5]
            x, _ = batch(items, keys, "cpu")
            m.preview_seed = SEED + j + int(part == "train")
            codes, _, _ = m.generate(x)
            for key, out in zip(keys, codes, strict=True):
                arrays[key] = out[out[:, 0] >= 0].numpy().astype("int16")
        assert set(arrays) == set(names) and len(arrays) == 20
        np.savez_compressed(run / f"{part}20-{n}.npz", **arrays)
