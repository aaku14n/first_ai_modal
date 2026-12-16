"""Monotonic word positions for the text-only Mimi experiment."""
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F


def spans(text):
    text = unicodedata.normalize("NFC", text.strip())
    parts = [m for m in re.finditer(r"\S+", text) if any(c.isalnum() for c in m.group())]
    if not parts:
        raise ValueError("At least one spoken word required")
    return parts


def durations(text, ticks, frames):
    """Snap gap midpoints to codec boundaries while reserving one frame per word."""
    words = spans(text)
    if len(ticks) != len(text) or min(ticks) <= 0 or frames < len(words):
        raise ValueError("Invalid word timing source")
    edges = [0]
    for i, (left, right) in enumerate(zip(words, words[1:]), 1):
        midpoint = (sum(ticks[:left.end()]) + sum(ticks[:right.start()])) / 16
        edges.append(min(max(edges[-1] + 1, round(midpoint)), frames - len(words) + i))
    edges.append(frames)
    return [b - a for a, b in zip(edges, edges[1:])]


class WordClock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.duration = nn.Sequential(nn.Linear(width * 3 + 3, 128), nn.GELU(), nn.Linear(128, 1))
        self.phase = nn.Embedding(34, width)
        self.current = nn.Linear(width, width)

    def encode(self, model, texts, speaker_ids=None):
        # Independent word encodings prevent the full sentence leaking through a local mask.
        words = [[m.group() for m in spans(t)] for t in texts]
        flat = [w for row in words for w in row]
        hidden, padding = model.encode_text(flat)
        # Preserve the current-word mask. The ID conditions duration and acoustics.
        if getattr(model.cfg, "speaker_count", 0):
            if speaker_ids is None or len(speaker_ids) != len(words) or any(
                type(i) is not int or not 0 <= i < model.cfg.speaker_count for i in speaker_ids
            ):
                raise ValueError("Expected one valid speaker ID per utterance")
            ids = [i for i, row in zip(speaker_ids, words, strict=True) for _ in row]
            hidden = hidden + model.speakers(torch.tensor(ids, device=hidden.device))[:, None, :]
        elif speaker_ids is not None:
            raise ValueError("This model has no speaker embeddings")
        lengths = (~padding).sum(1)
        pooled = (hidden * (~padding).unsqueeze(-1)).sum(1) / lengths[:, None]
        sizes = [len(row) for row in words]
        memory = nn.utils.rnn.pad_sequence(pooled.split(sizes), batch_first=True)
        # A long vowel or aspirated consonant can span several written characters.
        # Derive duration hints and attention ownership from the encoder tokens.
        counts = [[len(model.frontend.encode(w, model.cfg.max_text_bytes)) for w in row] for row in words]
        aux = memory.new_tensor([[[counts[i][j]/5, float(j == 0), float(j == len(row)-1)]
                                 for j, w in enumerate(row)] + [[0., 0., 0.]]*(max(sizes)-len(row))
                                 for i, row in enumerate(words)])
        padded = F.pad(memory, (0, 0, 1, 1))
        context = torch.cat([padded[:, :-2], memory, padded[:, 2:], aux], -1)
        # Estimate frame counts relative to a simple token-length prior.
        estimate = self.duration(context).squeeze(-1) + (aux[..., 0]*5 + 1).log()
        # Pack independent word encodings as token keys for decoder attention.
        indexes, owners = [], []
        base = 0
        width = hidden.shape[1]
        for row in counts:
            indexes.append([(base+j)*width+k for j, n in enumerate(row) for k in range(n)])
            owners.append([j for j, n in enumerate(row) for _ in range(n)])
            base += len(row)
        size = max(map(len, indexes))
        def pad(rows, fill):
            return torch.tensor([r+[fill]*(size-len(r)) for r in rows], device=hidden.device)
        keys = hidden.flatten(0, 1)[pad(indexes, 0)]
        return memory, estimate, words, keys, pad(owners, -1)

    def plan(self, memory, counts, owners):
        # One extra state for the end marker. Padded queries stay finite.
        n = max(map(sum, counts)) + 1
        ids, offsets = [], []
        for row in counts:
            if not row or any(d < 1 for d in row):
                raise ValueError("Every word needs at least one frame")
            ids.append([j for j, d in enumerate(row) for _ in range(d)] + [len(row)-1]*(n-sum(row)))
            offsets.append([min(k, 32) for d in row for k in range(d)] + [33]*(n-sum(row)))
        pos = torch.tensor(ids, device=memory.device)
        # Only tokens in the current word are visible to each attention head.
        mask = (owners[:, None, :] != pos[..., None]).repeat_interleave(self.heads, dim=0)
        current = memory.gather(1, pos[..., None].expand(-1, -1, memory.shape[-1]))
        hint = self.current(current) + self.phase(torch.tensor(offsets, device=memory.device))
        return hint, mask

    def supervised(self, memory, estimate, counts, targets, owners):
        if counts is None or len(counts) != len(targets):
            raise ValueError("Missing word durations")
        for row, target in zip(counts, targets, strict=True):
            if sum(row) != len(target):
                raise ValueError("Word durations do not cover the audio")
        expected = estimate.new_tensor([r + [0]*(estimate.shape[1]-len(r)) for r in counts])
        cost = (estimate - expected.clamp_min(1).log()).square()
        loss = (cost * (expected > 0)).sum() / (expected > 0).sum()
        hint, mask = self.plan(memory, counts, owners)
        return hint, mask, loss


def drop_history(x, probability, training):
    if not training or not probability:
        return x
    # Retain the beginning-of-speech marker. Mask whole preceding frames, not codebooks.
    keep = torch.rand((*x[:, 1:].shape[:2], 1), device=x.device) >= probability
    return torch.cat([x[:, :1], x[:, 1:] * keep], dim=1)
