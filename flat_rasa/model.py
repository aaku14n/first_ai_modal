"""Untimed phoneme-to-code model. No transcript, phone duration or reference length inputs."""

import json
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from clean_tts.model import SIZE, WIDTH, positions

from .prepare import BASE, OUT, PREVIEW
from .settings import BATCH, WIKI_ONLY

SEED = 314159
CAP = 188
BOS = SIZE


def data():
    rows = [json.loads(s) for s in (OUT / "phones.jsonl").read_text().splitlines()]
    vocab = {" ": 1}
    units = {p for r in rows if r["split"] == "train" for p in r["phonemes"]}
    vocab.update({p: i for i, p in enumerate(sorted(units - {" "}), 2)})
    split = {k: [] for k in ("train", "validation", "heldout")}
    items = {}
    # Sample counts control ordering only. They are never fields of a training example.
    counts = {r["clip_id"]: r["samples"] for r in json.loads((BASE / "source.json").read_text())["rows"]}
    with np.load(OUT / "targets.npz", allow_pickle=False) as store:
        for r in rows:
            assert set(r) == {"clip_id", "split", "phonemes"}
            name, phones = r["clip_id"], r["phonemes"]
            assert phones[-1] == " " and all(isinstance(p, str) and p != "." for p in phones)
            y = torch.from_numpy(store[name]).long()
            assert 0 < counts[name] <= 360000 and len(y) == (counts[name] + 1919) // 1920
            items[name] = (torch.tensor([vocab[p] for p in phones]), y)
            split[r["split"]].append(name)
    expected = [472, 56, 1] if WIKI_ONLY else [2592, 286, 10]
    assert len(items) == len(rows) == sum(expected) and list(map(len, split.values())) == expected
    if WIKI_ONLY:
        assert all(k.startswith("HIN_M_WIKI_") for k in items)
    for v in split.values():
        v.sort(key=counts.get)
    if not WIKI_ONLY:
        assert set(PREVIEW) <= set(split["train"])
    return items, split, vocab, counts


def groups(names, epoch=0):
    batches = [names[i : i + BATCH] for i in range(0, len(names), BATCH)]
    if epoch:
        random.Random(SEED + epoch).shuffle(batches)
    return batches


def batch(items, names, device):
    x, y = zip(*(items[k] for k in names), strict=True)
    return (
        pad_sequence(x, batch_first=True).to(device),
        pad_sequence(y, batch_first=True, padding_value=-100).to(device),
    )


class Model(nn.Module):
    def __init__(self, vocab):
        super().__init__()

        def block():
            return nn.TransformerEncoderLayer(
                WIDTH, 4, WIDTH * 3, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )

        self.phones = nn.Embedding(vocab + 1, WIDTH, padding_idx=0)
        self.encoder = nn.TransformerEncoder(block(), 2, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.history = nn.Embedding(SIZE + 1, WIDTH)
        self.temporal = block()
        self.cross = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.frames = block()
        self.first = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, SIZE))
        self.stop = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        self.first_embedding = nn.Embedding(SIZE, WIDTH)
        self.refine = block()
        self.rest = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 7 * SIZE))
        self.register_buffer("causal", torch.ones(CAP, CAP, dtype=torch.bool).triu(1), persistent=False)

    def encode(self, x):
        z = self.phones(x)
        return self.encoder(z + positions(z.size(1), z), src_key_padding_mask=x.eq(0))

    def decode(self, memory, pad, prev, inspect=False):
        t = prev.size(1)
        mask = self.causal[:t, :t]
        q = self.history(prev)
        q = self.temporal(q + positions(t, q), src_mask=mask)
        ctx, att = self.cross(
            q, memory, memory, key_padding_mask=pad, need_weights=inspect, average_attn_weights=False
        )
        h = self.frames(q + ctx, src_mask=mask)
        return h, att

    def details(self, h, coarse, pad):
        mixed = self.refine(h + self.first_embedding(coarse), src_key_padding_mask=pad)
        return self.rest(mixed).unflatten(-1, (7, SIZE))

    def forward(self, x, y, *, inspect=False, history=None):
        # Optional mixed history is already shifted. Targets always remain intact.
        prev = F.pad(y[:, :-1, 0].clamp_min(0), (1, 0), value=BOS) if history is None else history
        h, att = self.decode(self.encode(x), x.eq(0), prev, inspect)
        first = self.first(h)
        rest = self.details(h, first.detach().argmax(-1), y[:, :, 0].eq(-100))
        out = torch.cat([first.unsqueeze(2), rest], 2), self.stop(h).squeeze(-1)
        return (*out, att) if inspect else out

    @torch.inference_mode()
    def generate(self, x):
        assert not self.training
        mem = self.encode(x)
        prev = x.new_full((len(x), 1), BOS)
        lengths = x.new_zeros(len(x))
        states, weights, choices = [], [], []
        for t in range(CAP):
            h, a = self.decode(mem, x.eq(0), prev, True)
            z = h[:, -1:]
            b = self.first(z).argmax(-1)
            choices.append(b)
            states.append(z.clone())
            weights.append(a[:, :, -1:].clone())
            ends = self.stop(z)[:, 0, 0] >= 0
            lengths[(lengths == 0) & ends] = t + 1
            if lengths.min().item() > 0:
                break
            prev = torch.cat([prev, b], 1)
        first = torch.cat(choices, 1)
        pad = (
            torch.arange(first.size(1), device=x.device)[None, :]
            >= lengths.masked_fill(lengths == 0, CAP)[:, None]
        )
        detail = self.details(torch.cat(states, 1), first, pad).argmax(-1)
        return (
            torch.cat([first.unsqueeze(2), detail], 2).masked_fill(pad.unsqueeze(-1), -1),
            torch.cat(weights, 2),
            lengths.eq(0),
        )


def loss(model, x, y):
    logits, stop = model(x, y)
    return code_loss(logits, stop, y)


def code_loss(logits, stop, y):
    valid = y[:, :, 0].ne(-100)
    errors = F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").view_as(y)
    denom = valid.sum(1)
    books = (errors.sum(1) / denom[:, None]).mean(0)
    last = valid & ~F.pad(valid[:, 1:], (0, 1))
    ending = F.binary_cross_entropy_with_logits(stop, last.float(), reduction="none")
    eos = ((ending * valid).sum(1) / denom).mean()
    return books.mean() + eos, books.detach(), eos.detach()
