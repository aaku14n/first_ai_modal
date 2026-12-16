"""Monotone focus shared across four cross-attention heads."""
from .model import Model, WIDTH, positions

import torch
from torch import nn
from torch.nn import functional as F

class ForwardFocus(nn.Module):
    def __init__(self, width, heads=4, sigma=2.0):
        super().__init__()
        self.step = nn.Linear(width, 1)
        nn.init.zeros_(self.step.weight)
        nn.init.constant_(self.step.bias, 0.8)
        self.heads, self.sigma = heads, sigma

    def forward(self, q, tokens):
        # 0 = padding, 1 = word boundary. Only sounds advance the index.
        sound = tokens.gt(1)
        pos = (sound.long().cumsum(-1) - 1).clamp_min(0).to(q.dtype)
        delta = F.relu(self.step(q).squeeze(-1))
        center = delta.cumsum(1)  # fractional phoneme positions
        focus = torch.minimum(center, pos.amax(1, keepdim=True))
        distance = pos[:, None, :] - focus[:, :, None]
        bias = -0.5 * (distance / self.sigma).square()
        bias = bias.masked_fill(tokens[:, None, :].eq(0), float("-inf"))
        return bias.repeat_interleave(self.heads, dim=0), center, pos

def position_loss(center, pos, overlap):
    weight = overlap.sum(-1)
    target = (overlap * pos[:, None, :]).sum(-1) / weight.clamp_min(1e-6)
    error = F.smooth_l1_loss(center, target, reduction="none")
    return (error * weight).sum() / weight.sum().clamp_min(1e-6)


POSITION_WEIGHT = 0.001


class PositionModel(Model):
    def __init__(self, vocab):
        super().__init__(vocab)
        self.focus = ForwardFocus(WIDTH)

    def encode(self, x):
        return super().encode(x), x

    def decode(self, memory, pad, prev, inspect=False):
        encoded, tokens = memory
        t = prev.size(1)
        mask = self.causal[:t, :t]
        q = self.history(prev)
        q = self.temporal(q + positions(t, q), src_mask=mask)
        bias, self.center, self.phoneme_pos = self.focus(q, tokens)
        ctx, att = self.cross(q, encoded, encoded, attn_mask=bias,
                              need_weights=inspect, average_attn_weights=False)
        return self.frames(q + ctx, src_mask=mask), att

    def alignment_loss(self, overlap):
        return position_loss(self.center, self.phoneme_pos, overlap)
