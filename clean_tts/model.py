"""Sentence-level, duration-guided Hindi speech model. No audio history input."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import FRAME, GAP, PAD

WIDTH = 192
BOOKS = 8
SIZE = 2048
TICK = 240  # 10 ms, for log duration regression


def positions(length, like):
    x = torch.arange(length, device=like.device, dtype=like.dtype)[:, None]
    f = torch.arange(0, WIDTH, 2, device=like.device, dtype=like.dtype)
    phase = x * torch.exp(-math.log(10000) * f / WIDTH)
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)


def frame_mix(samples):
    """Exact fractional occupancy. Padding never extends the final phoneme."""
    ends = samples.cumsum(1)
    starts = ends - samples
    lengths = (ends[:, -1] + FRAME - 1) // FRAME
    frames = torch.arange(int(lengths.max().item()), device=samples.device)
    left = frames[None, :, None] * FRAME
    overlap = torch.minimum(ends[:, None], left + FRAME) - torch.maximum(starts[:, None], left)
    return overlap.clamp_min(0).float() / FRAME, frames[None, :] >= lengths[:, None]


class SpeechModel(nn.Module):
    def __init__(self, phones):
        super().__init__()
        self.phones = nn.Embedding(phones + 2, WIDTH, padding_idx=PAD)

        def block():
            return nn.TransformerEncoderLayer(
                WIDTH, 4, 3 * WIDTH, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
            )

        self.encoder = nn.TransformerEncoder(block(), 2, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.duration = nn.Sequential(nn.Linear(WIDTH, 96), nn.GELU(), nn.Linear(96, 1))
        # Neutral initialization: roughly 80 ms per phone and zero at word boundaries.
        self.register_buffer("prior", torch.tensor(math.log1p(8.0)))
        self.cross = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.frames = block()
        self.first = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, SIZE))
        self.first_embedding = nn.Embedding(SIZE, WIDTH)
        self.refine = block()
        self.rest = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, (BOOKS - 1) * SIZE))

    def forward(self, tokens, samples=None):
        """Return code logits, predicted log durations, samples used, frame padding and attention."""
        pad = tokens.eq(PAD)
        phone = tokens.gt(GAP)
        x = self.phones(tokens)
        memory = self.encoder(x + positions(x.size(1), x), src_key_padding_mask=pad)
        log_ticks = self.duration(memory).squeeze(-1) + phone.float() * self.prior
        if samples is None:
            ticks = torch.expm1(log_ticks.clamp(0, math.log1p(150))).round().long()
            samples = torch.maximum(ticks, 2 * phone.long()).masked_fill(pad, 0) * TICK
        mix, frame_pad = frame_mix(samples)
        query = mix @ memory
        query = query + positions(query.size(1), query)
        # The duration plan initializes queries. All real tokens remain visible to every head.
        context, attention = self.cross(
            query, memory, memory, key_padding_mask=pad, average_attn_weights=False
        )
        h = self.frames(query + context, src_key_padding_mask=frame_pad)
        first = self.first(h)
        # The other seven books see our own first prediction in training and inference.
        # The hard decision has no gradient. Book 1 is trained by its own cross entropy.
        coarse = self.first_embedding(first.argmax(-1))
        fine = self.refine(h + coarse, src_key_padding_mask=frame_pad)
        rest = self.rest(fine).unflatten(-1, (BOOKS - 1, SIZE))
        return torch.cat((first.unsqueeze(2), rest), dim=2), log_ticks, samples, frame_pad, attention

    @torch.no_grad()
    def generate(self, tokens):
        if self.training:
            raise RuntimeError("Call eval() before text-only generation")
        logits, _, samples, pad, attention = self(tokens)
        return logits.argmax(-1).masked_fill(pad.unsqueeze(-1), -1), samples, attention


def objective(model, batch):
    tokens, samples, peaks, targets = batch
    logits, log_ticks, _, _, _ = model(tokens, samples)
    # Average each clip equally, ignoring missing frames in a padded batch.
    errors = F.cross_entropy(logits.flatten(0, 2), targets.flatten(), reduction="none").view_as(targets)
    valid = targets.ne(-100)
    code_loss = (errors.sum(1) / valid.sum(1)).mean(0)
    # Peaks influence only the confidence of the duration targets. Gap labels are separate.
    weights = torch.where(tokens.eq(GAP), 1.0, peaks.clamp(0.1, 1.0)).masked_fill(tokens.eq(PAD), 0.0)
    duration_error = F.smooth_l1_loss(log_ticks, torch.log1p(samples.float() / TICK), reduction="none")
    duration_loss = ((duration_error * weights).sum(1) / weights.sum(1)).mean()
    return code_loss.mean() + 0.25 * duration_loss, code_loss.detach(), duration_loss.detach()
