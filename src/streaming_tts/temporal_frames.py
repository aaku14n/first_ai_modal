"""Small causal residual decoder for text-conditioned frame features."""

from torch import nn
from torch.nn import functional as F

from .frame_probe import CharacterFrames


class FrameHistory(nn.Module):
    """Mix the current and six preceding hidden frames, without future frame context."""

    def __init__(self, width=384, hidden=96):
        super().__init__()
        self.first = nn.Conv1d(width, hidden, 3, dilation=1)
        self.second = nn.Conv1d(hidden, width, 3, dilation=2)

    def forward(self, x):
        single = x.ndim == 2
        h = (x.unsqueeze(0) if single else x).transpose(1, 2).contiguous()
        z = F.gelu(self.first(F.pad(h, (2, 0))))
        z = self.second(F.pad(z, (4, 0))).transpose(1, 2)
        return x + (z[0] if single else z)


class TemporalFrames(CharacterFrames):
    """Share the base initialization, duration predictor and output projection."""

    def __init__(self, vocab_size, bins=769):
        super().__init__(vocab_size, bins=bins)
        self.head.insert(4, FrameHistory())
