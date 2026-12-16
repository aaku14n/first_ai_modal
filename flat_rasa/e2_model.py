"""E2. Four-codebook history and a strictly causal decoder within each frame."""

import torch
from torch import nn
from torch.nn import functional as F

from .depth_model import sample
from .model import BOS, CAP, SIZE, WIDTH
from .position import PositionModel

BOOKS = 4
WEIGHTS = [1.0, 0.1, 0.1, 0.1]


class FrameHistory(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(SIZE + 1, WIDTH) for _ in range(BOOKS))

    def forward(self, frames):
        if frames.ndim != 3 or frames.size(-1) != BOOKS:
            raise ValueError("Expected four codes per frame")
        return sum(e(frames[..., i]) for i, e in enumerate(self.embeddings))


class DepthDecoder(nn.Module):
    """Independent frames. Slot i sees only lower codes 0 through i."""

    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(WIDTH, WIDTH)
        self.codes = nn.ModuleList(nn.Embedding(SIZE, WIDTH) for _ in range(BOOKS - 1))
        self.pos = nn.Parameter(torch.zeros(BOOKS - 1, WIDTH))
        layer = nn.TransformerEncoderLayer(
            WIDTH, 4, 3 * WIDTH, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.net = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.heads = nn.ModuleList(nn.Linear(WIDTH, SIZE) for _ in self.codes)
        self.register_buffer(
            "mask", torch.ones(BOOKS - 1, BOOKS - 1, dtype=torch.bool).triu(1), persistent=False
        )

    def forward(self, h, lower, *, last_only=False):
        k = lower.size(-1)
        assert 1 <= k < BOOKS
        z = torch.stack([self.codes[i](lower[..., i]) for i in range(k)], -2)
        z = z + self.inp(h).unsqueeze(-2) + self.pos[:k]
        z = self.net(z.reshape(-1, k, WIDTH), mask=self.mask[:k, :k]).reshape_as(z)
        if last_only:
            return self.heads[k - 1](z[..., -1, :])
        return torch.stack([self.heads[i](z[..., i, :]) for i in range(k)], -2)


class FourBookModel(PositionModel):
    preview_seed = 314160

    def __init__(self, vocab):
        super().__init__(vocab)
        del self.first_embedding, self.refine, self.rest
        self.history = FrameHistory()
        self.depth = DepthDecoder()

    def forward(self, x, y, *, inspect=False):
        if y.size(-1) != BOOKS:
            raise ValueError("E2 accepts four targets only")
        # Time shift and depth shift are independent. Loss ignores padding (-100).
        valid_codes = y.clamp_min(0)
        prev = F.pad(valid_codes[:, :-1], (0, 0, 1, 0), value=BOS)
        h, att = self.decode(self.encode(x), x.eq(0), prev, inspect)
        logits = torch.cat([self.first(h).unsqueeze(2), self.depth(h, valid_codes[:, :, :-1])], 2)
        out = logits, self.stop(h).squeeze(-1)
        return (*out, att) if inspect else out

    @torch.inference_mode()
    def generate(self, x, *, real_first=None, seed=None):
        """Oracle test takes ONLY recorded book 1 and uses its length. No other reference input."""
        if self.training:
            raise RuntimeError("Call eval before generation")
        if x.device.type != "cpu":
            raise ValueError("Preview sampling uses independent CPU generators")
        if seed is None:
            seed = self.preview_seed
            self.preview_seed -= 1
        rng = [torch.Generator().manual_seed(seed + i * 1000) for i in range(BOOKS)]
        mem = self.encode(x)
        prev = x.new_full((len(x), 1, BOOKS), BOS)
        lengths = x.new_zeros(len(x))
        limit = CAP
        if real_first is not None:
            assert real_first.ndim == 2 and len(x) == len(real_first)
            limit = real_first.size(1)
            lengths = real_first.ge(0).sum(1)
            assert 0 < lengths.min() and limit <= CAP
            assert torch.equal(real_first.ge(0), torch.arange(limit)[None, :] < lengths[:, None])
        weights = []
        for t in range(limit):
            h, a = self.decode(mem, x.eq(0), prev, True)
            z = h[:, -1]
            first = (
                sample(self.first(z), generator=rng[0])
                if real_first is None
                else real_first[:, t].clamp_min(0)
            )
            frame = first[:, None]
            for i in range(1, BOOKS):
                logits = self.depth(z, frame, last_only=True)
                frame = torch.cat([frame, sample(logits, generator=rng[i])[:, None]], 1)
            prev = torch.cat([prev, frame[:, None]], 1)
            weights.append(a[:, :, -1:].clone())
            if real_first is None:
                lengths[(lengths == 0) & (self.stop(z).squeeze(-1) >= 0)] = t + 1
                if lengths.min().item():
                    break
        pad = torch.arange(t + 1)[None, :] >= lengths.masked_fill(lengths == 0, CAP)[:, None]
        return prev[:, 1:].masked_fill(pad[:, :, None], -1), torch.cat(weights, 2), lengths.eq(0)
