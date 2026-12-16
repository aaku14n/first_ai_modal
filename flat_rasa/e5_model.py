"""Fresh streaming Hindi TTS with configurable codebooks, attention width and depth."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .depth_model import sample
from .e4_model import FocusStop, K, cache_step, coordinates
from .e4_model import StreamingModel as E4
from .e5_plan import ARMS, EVAL, MODEL
from .model import BOS, CAP, SEED, SIZE
from .position import ForwardFocus


def positions(length, like):
    width = like.size(-1)
    x = torch.arange(length, device=like.device, dtype=like.dtype)[:, None]
    f = torch.arange(0, width, 2, device=like.device, dtype=like.dtype)
    phase = x * torch.exp(-math.log(10000) * f / width)
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)


def block(width, heads):
    return nn.TransformerEncoderLayer(
        width,
        heads,
        width * 3,
        dropout=MODEL["dropout"],
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class FrameHistory(nn.Module):
    def __init__(self, books, width):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(SIZE + 1, width) for _ in range(books))

    def forward(self, frames):
        if frames.ndim != 3 or frames.size(-1) != len(self.embeddings):
            raise ValueError("Expected configured codes per frame")
        return sum(embedding(frames[..., i]) for i, embedding in enumerate(self.embeddings))


class DepthDecoder(nn.Module):
    def __init__(self, books, width, heads, depth):
        super().__init__()
        k = books - 1
        self.inp = nn.Linear(width, width)
        self.codes = nn.ModuleList(nn.Embedding(SIZE, width) for _ in range(k))
        self.pos = nn.Parameter(torch.zeros(k, width))
        self.net = nn.TransformerEncoder(
            block(width, heads), depth, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.heads = nn.ModuleList(nn.Linear(width, SIZE) for _ in range(k))
        self.register_buffer("mask", torch.ones(k, k, dtype=torch.bool).triu(1), persistent=False)

    def forward(self, h, lower, *, last_only=False):
        k = lower.size(-1)
        if not 1 <= k <= len(self.codes):
            raise ValueError("Depth input count")
        z = torch.stack([self.codes[i](lower[..., i]) for i in range(k)], -2)
        z = z + self.inp(h).unsqueeze(-2) + self.pos[:k]
        z = self.net(z.reshape(-1, k, z.size(-1)), mask=self.mask[:k, :k]).reshape_as(z)
        if last_only:
            return self.heads[k - 1](z[..., -1, :])
        return torch.stack([self.heads[i](z[..., i, :]) for i in range(k)], -2)


class HalfPositionStop(FocusStop):
    """Allow EOS and start the five-frame grace period within half a position of the end."""

    def decide(self, frame, logits, complete, center, last):
        return super().decide(frame, logits, complete, center, last - 0.5)


class EndOfWordStop(FocusStop):
    """Diagnostic policy only. EOS may fire on the final phone, forced stop stays unchanged."""

    def decide(self, frame, logits, complete, center, last):
        regular = super().decide(frame, logits, complete, center, last)
        return regular | ((logits >= 0) & complete & (center >= last - 1.5))


class StreamingModel(E4):
    stop_policy = HalfPositionStop
    focus_stop = True
    first_temperature = EVAL["candidate_temperature"]

    def __init__(self, vocab, arm=None, *, books=None, width=None, depth=None):
        nn.Module.__init__(self)
        self.arm = arm or ("e5-main" if books == 8 else "e5-base")
        spec = ARMS[self.arm]
        self.books = books = books or spec["books"]
        self.width = width = width or spec["width"]
        depth = depth or spec["depth"]
        if books not in (4, 8) or width not in (192, 256, 320) or depth not in (2, 3, 4):
            raise ValueError("Invalid model dimensions")
        # Width / 48 is fractional for 256 and 320. Use 8 equal heads there.
        self.heads = heads = 4 if width == 192 else 8
        self.phones = nn.Embedding(vocab + 1, width, padding_idx=0)
        self.encoder = nn.TransformerEncoder(
            block(width, heads), 2, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.temporal = block(width, heads)
        self.cross = nn.MultiheadAttention(width, heads, batch_first=True)
        self.frames = block(width, heads)
        self.first = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, SIZE))
        self.stop = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.register_buffer("causal", torch.ones(CAP, CAP, dtype=torch.bool).triu(1), persistent=False)
        self.focus = ForwardFocus(width, heads)
        self.history = FrameHistory(books, width)
        self.depth = DepthDecoder(books, width, heads, depth)
        self.speakers = nn.Embedding(MODEL["speaker_slots"], width)
        self.sentence = nn.Embedding(MODEL["sentence_slots"], width)
        self.styles = nn.Embedding(MODEL["style_slots"], width)
        nn.init.zeros_(self.sentence.weight)
        nn.init.zeros_(self.styles.weight)

    def attend(self, q, memory, center, inspect):
        encoded, tokens, _ = memory
        pos = coordinates(tokens).to(q.dtype)
        focus = center.minimum(pos.amax(1, keepdim=True))
        distance = pos[:, None] - focus[:, :, None]
        bias = (-0.5 * (distance / self.focus.sigma).square()).masked_fill(
            tokens[:, None].eq(0), float("-inf")
        )
        edge = focus.ceil()[:, :, None]
        # Exactly one representation of any visible token. No composed +16 lookahead.
        full = bias.masked_fill(pos[:, None] > edge, float("-inf"))
        fringe = bias.masked_fill((pos[:, None] <= edge) | (pos[:, None] > edge + K), float("-inf"))
        mask = torch.cat([full, fringe], -1).repeat_interleave(self.heads, dim=0)
        context, att = self.cross(
            q, encoded, encoded, attn_mask=mask, need_weights=inspect, average_attn_weights=False
        )
        if inspect:
            left, right = att.chunk(2, dim=-1)
            att = left + right
        return q + context, att

    def decode(self, memory, pad, prev, inspect=False):
        _, tokens, voice = memory
        t = prev.size(1)
        mask = self.causal[:t, :t]
        q = self.history(prev) + voice
        q = self.temporal(q + positions(t, q), src_mask=mask)
        self.center = F.relu(self.focus.step(q).float().squeeze(-1)).cumsum(1)
        self.phoneme_pos = coordinates(tokens).to(q.dtype)
        ctx, att = self.attend(q, memory, self.center, inspect)
        return self.frames(ctx, src_mask=mask), att

    def choose(self, z, rng, first=None):
        if first is None and self.first_temperature == 0:
            first = self.first(z).argmax(-1)
        if first is None:
            first = sample(self.first(z).cpu(), self.first_temperature, EVAL["top_k"], generator=rng).to(
                z.device
            )
        frame = first[:, None]
        for _ in range(self.books - 1):
            logits = self.depth(z, frame, last_only=True)
            frame = torch.cat([frame, logits.argmax(-1, keepdim=True)], 1)
        return frame

    def condition(self, sid, sentence_type, style_id):
        def ids(value):
            return torch.as_tensor(value, device=sid.device, dtype=torch.long).reshape(-1).expand_as(sid)

        return (self.speakers(sid) + self.styles(ids(style_id)) + self.sentence(ids(sentence_type)))[:, None]

    def encode(self, x, speaker_id=0, sentence_type=0, style_id=0):
        # Only the final encoder layer can spend lookahead. The causal version
        # of that layer supplies the right-hand fringe of cross-attention.
        sid = torch.as_tensor(speaker_id, dtype=torch.long, device=x.device).reshape(-1).expand(len(x))
        voice = self.condition(sid, sentence_type, style_id)
        z = self.phones(x)
        pos = coordinates(x)
        width = x.size(1)
        future = torch.ones(width, width, dtype=torch.bool, device=x.device).triu(1)
        mask = (pos[:, None, :] > pos[:, :, None] + K).repeat_interleave(self.heads, dim=0)
        z = self.encoder.layers[0](z + positions(width, z), src_mask=future, src_key_padding_mask=x.eq(0))
        last = self.encoder.layers[1]
        contextual = self.encoder.norm(last(z, src_mask=mask, src_key_padding_mask=x.eq(0))) + voice
        causal = self.encoder.norm(last(z, src_mask=future, src_key_padding_mask=x.eq(0))) + voice
        return torch.cat([contextual, causal], 1), x, voice

    def forward(self, x, y, *, speaker_id=0, sentence_type=0, style_id=0, inspect=False):
        valid = y.clamp_min(0)
        prev = F.pad(valid[:, :-1], (0, 0, 1, 0), value=BOS)
        h, att = self.decode(self.encode(x, speaker_id, sentence_type, style_id), None, prev, inspect)
        out = (
            torch.cat([self.first(h).unsqueeze(2), self.depth(h, valid[:, :, :-1])], 2),
            self.stop(h).squeeze(-1),
        )
        return (*out, att) if inspect else out

    @torch.inference_mode()
    def generate(
        self,
        x,
        *,
        speaker_id=0,
        sentence_type=0,
        style_id=0,
        real_first=None,
        seed=None,
        cached=True,
        limit=CAP,
    ):
        if self.training:
            raise RuntimeError("Call eval before generation")
        mem = self.encode(x, speaker_id, sentence_type, style_id)
        if seed is None:
            seed = self.preview_seed
        rng = torch.Generator().manual_seed(seed)
        lengths = x.new_zeros(len(x))
        if real_first is not None:
            limit = real_first.size(1)
            lengths = real_first.ge(0).sum(1)
            assert (lengths > 0).all()
        assert 0 < limit <= CAP
        prev = x.new_full((len(x), 1, self.books), BOS)
        increments = []
        past = frames = None
        weights = []
        policy = self.stop_policy(self.focus_stop)
        last = x.gt(1).sum(1) - 1
        pe = positions(limit, mem[0])
        for t in range(limit):
            if cached:
                q, past = cache_step(self.temporal, self.history(prev[:, -1:]) + mem[2] + pe[t], past)
                increments.append(F.relu(self.focus.step(q).float().squeeze(-1)))
                center = torch.cat(increments, 1).cumsum(1)[:, -1:]
                mixed, a = self.attend(q, mem, center, True)
                h, frames = cache_step(self.frames, mixed, frames)
            else:
                h, a = self.decode(mem, None, prev, True)
            weights.append(a[:, :, -1:])
            z = h[:, -1]
            first = None if real_first is None else real_first[:, t].clamp_min(0)
            frame = self.choose(z, rng, first)
            prev = torch.cat([prev, frame[:, None]], dim=1)
            if real_first is None:
                current = center if cached else self.center
                done = policy.decide(t, self.stop(z).squeeze(1), True, current[:, -1], last)
                lengths[(lengths == 0) & done] = t + 1
                if lengths.min().item():
                    break
        if cached:
            self.center = torch.cat(increments, 1).cumsum(1)
        pad = torch.arange(t + 1, device=x.device)[None] >= lengths.masked_fill(lengths == 0, limit)[:, None]
        return prev[:, 1:].masked_fill(pad[:, :, None], -1), torch.cat(weights, 2), lengths.eq(0)

    @torch.inference_mode()
    def stream(self, words, *, speaker_id=0, sentence_type=0, style_id=0, seed=SEED, available=None):
        """Consume an iterator of available word token lists and explicit final flags."""
        if self.training:
            raise RuntimeError("Use eval() for streaming")
        source = iter(words)
        rng = torch.Generator().manual_seed(seed)
        device = self.speakers.weight.device
        voice = self.condition(torch.tensor([speaker_id], device=device), sentence_type, style_id)
        self.stream_focus = []
        pe = positions(CAP, voice)
        prev = torch.full((1, 1, self.books), BOS, device=device, dtype=torch.long)
        increments = []
        past = frames = mem = None
        tokens = []
        received = 0
        complete = False
        policy = self.stop_policy(self.focus_stop)
        self.stream_stop = policy
        for t in range(CAP):
            q, past = cache_step(self.temporal, self.history(prev) + voice + pe[t], past)
            increments.append(F.relu(self.focus.step(q).float().squeeze(-1)))
            center = torch.cat(increments, 1).cumsum(1)[:, -1:]
            self.stream_focus.append(center.detach())
            required = int(center.ceil().item()) + K + 1
            waits = 0
            while not complete and (received < required or (available is not None and available())):
                word, complete = next(source)
                assert word and word[-1] == 1 and all(p > 1 for p in word[:-1]) and len(word) > 1
                tokens.extend(word)
                received += len(word) - 1
                waits += 1
            if waits:
                mem = self.encode(torch.tensor([tokens], device=device), speaker_id, sentence_type, style_id)
            mixed, att = self.attend(q, mem, center, True)
            h, frames = cache_step(self.frames, mixed, frames)
            prev = self.choose(h[:, 0], rng)[:, None]
            end = bool(policy.decide(t, self.stop(h).reshape(1), complete, center[:, 0], received - 1))
            yield prev[0, 0], att[0, :, 0], end, waits
            if end:
                break
