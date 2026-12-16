"""Continuous, monotone timing from text. No IDs, aligner or reference durations at synthesis."""
import torch
from torch import nn
from torch.nn import functional as F

from .temporal_frames import TemporalFrames


def positions(weights, valid, frames, time):
    """Invert cumulative token durations at frame centers, preserving fractional positions."""
    weights = weights.masked_fill(~valid, 0)
    ends = weights.cumsum(-1)
    tick = (time + 0.5) * (ends[:, -1:] / frames[:, None].float())
    # Segment choice is piecewise constant. Keep gradients through both boundaries.
    token = (tick[:, :, None] >= ends.detach()[:, None, :]).sum(-1)
    token = torch.minimum(token, valid.long().sum(-1, keepdim=True) - 1)
    start = (ends - weights).gather(1, token)
    offset = (tick - start) / weights.gather(1, token)
    return token.float() + offset.clamp(0, 1) - 0.5


class TimedFrames(TemporalFrames):
    """Same total-duration predictor and acoustic head, plus text-dependent relative durations."""

    def __init__(self, vocab_size, bins=769):
        super().__init__(vocab_size, bins)
        self.timing = nn.Sequential(nn.Linear(160, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))
        # Initialize with the original uniform grid.
        nn.init.zeros_(self.timing[-1].weight)

    def proportions(self, ctx):
        # Keep the acoustic encoder from stretching the grid directly.
        z = F.layer_norm(ctx.detach(), (160,))
        return self.timing(z).squeeze(-1).tanh().exp()

    def frame_positions(self, ctx, valid, frames, time):
        return positions(self.proportions(ctx), valid, frames, time)

    @torch.no_grad()
    def generate(self, ids):
        from .frame_batch import batched_frames

        if ids.ndim != 1 or not len(ids):
            raise ValueError("Need a nonempty text sequence")
        return batched_frames(self, [ids])[0][0]

    @torch.no_grad()
    def durations(self, ids):
        ctx, length = self.encode(ids)
        weights = self.proportions(ctx)
        return weights * (length.round().clamp(2, 2048) / weights.sum())


def timing_objective(weights, valid, target):
    """Match relative lengths and cumulative boundaries, excluding padding."""
    n = valid.sum(-1, keepdim=True)
    target = target.masked_fill(~valid, 0.0)
    weights = weights.masked_fill(~valid, 0.0)
    pred = weights * (n / weights.sum(-1, keepdim=True))
    goal = target * (n / target.sum(-1, keepdim=True))
    duration = F.smooth_l1_loss(pred, goal, reduction="none")
    boundary = F.smooth_l1_loss(pred.cumsum(-1), goal.cumsum(-1), reduction="none")
    return ((duration + 0.35 * boundary) * valid).sum(-1) / n.squeeze(-1)
