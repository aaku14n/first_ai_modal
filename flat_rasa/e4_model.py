"""E4 phoneme streaming, with one shared lookahead budget and causal frame caches."""

import torch
from torch import nn
from torch.nn import functional as F

from .depth_model import sample
from .e2_model import BOOKS, FourBookModel
from .e4_plan import SETTINGS
from .model import BOS, CAP, SEED, WIDTH, positions

K = SETTINGS["model"]["lookahead_phonemes"]


def coordinates(tokens):
    return (tokens.gt(1).long().cumsum(1) - 1).clamp_min(0)


def cache_step(block, x, state):
    """Incremental pre-norm TransformerEncoderLayer, one query against all historical K,V."""
    assert not block.training and block.norm_first and x.shape[1] == 1
    mha = block.self_attn
    q, k, v = F.linear(block.norm1(x), mha.in_proj_weight, mha.in_proj_bias).chunk(3, -1)

    def heads(z):
        return z.view(len(z), 1, mha.num_heads, -1).transpose(1, 2)

    q, k, v = map(heads, (q, k, v))
    if state is not None:
        k = torch.cat([state[0], k], 2)
        v = torch.cat([state[1], v], 2)
    summary = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape_as(x)
    x = x + mha.out_proj(summary)
    return x + block.linear2(block.activation(block.linear1(block.norm2(x)))), (k, v)


def stop_allowed(logits, complete):
    return (logits >= 0) & complete


class FocusStop:
    """Optional inference policy. Use zero-based phone positions, excluding spaces."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.arrival = None
        self.first_eos = None
        self.forced = None

    def decide(self, frame, logits, complete, center, last):
        eos = stop_allowed(logits, complete)
        reached = (center >= last) & complete
        if self.arrival is None:
            self.arrival = torch.full_like(center, -1, dtype=torch.long)
            self.first_eos = self.arrival.clone()
        self.arrival.masked_fill_(reached & self.arrival.lt(0), frame)
        self.first_eos.masked_fill_(eos & self.first_eos.lt(0), frame)
        self.forced = reached & (frame - self.arrival >= 5) & ~eos
        return (reached & (eos | self.forced)) if self.enabled else eos


class StreamingModel(FourBookModel):
    focus_stop = False
    first_temperature = 0.6

    def __init__(self, vocab):
        super().__init__(vocab)
        self.speakers = nn.Embedding(16, WIDTH)
        for module in self.modules():
            if (
                isinstance(module, nn.Dropout)
                or isinstance(module, nn.MultiheadAttention)
                and module.dropout > 0
            ):
                if isinstance(module, nn.Dropout):
                    module.p = 0.2
                else:
                    module.dropout = 0.2

    def encode(self, x, speaker_id=0):
        # Only the final encoder layer can spend lookahead. The causal version
        # of that layer supplies the right-hand fringe of cross-attention.
        sid = torch.as_tensor(speaker_id, dtype=torch.long, device=x.device).reshape(-1).expand(len(x))
        voice = self.speakers(sid)[:, None]
        z = self.phones(x)
        pos = coordinates(x)
        width = x.size(1)
        future = torch.ones(width, width, dtype=torch.bool, device=x.device).triu(1)
        mask = (pos[:, None, :] > pos[:, :, None] + K).repeat_interleave(4, dim=0)
        z = self.encoder.layers[0](z + positions(width, z), src_mask=future, src_key_padding_mask=x.eq(0))
        last = self.encoder.layers[1]
        contextual = self.encoder.norm(last(z, src_mask=mask, src_key_padding_mask=x.eq(0))) + voice
        causal = self.encoder.norm(last(z, src_mask=future, src_key_padding_mask=x.eq(0))) + voice
        return torch.cat([contextual, causal], 1), x, voice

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
        mask = torch.cat([full, fringe], -1).repeat_interleave(4, dim=0)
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

    def forward(self, x, y, *, speaker_id=0, inspect=False):
        valid = y.clamp_min(0)
        prev = F.pad(valid[:, :-1], (0, 0, 1, 0), value=BOS)
        h, att = self.decode(self.encode(x, speaker_id), None, prev, inspect)
        out = (
            torch.cat([self.first(h).unsqueeze(2), self.depth(h, valid[:, :, :-1])], 2),
            self.stop(h).squeeze(-1),
        )
        return (*out, att) if inspect else out

    @torch.inference_mode()
    def generate(self, x, *, speaker_id=0, real_first=None, seed=None, cached=True, limit=CAP):
        if self.training:
            raise RuntimeError("Call eval before generation")
        mem = self.encode(x, speaker_id)
        if seed is None:
            seed = self.preview_seed
        rng = torch.Generator().manual_seed(seed)
        lengths = x.new_zeros(len(x))
        if real_first is not None:
            limit = real_first.size(1)
            lengths = real_first.ge(0).sum(1)
            assert (lengths > 0).all()
        assert 0 < limit <= CAP
        prev = x.new_full((len(x), 1, BOOKS), BOS)
        increments = []
        past = frames = None
        weights = []
        policy = FocusStop(self.focus_stop)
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

    def choose(self, z, rng, first=None):
        if first is None:
            first = sample(self.first(z).cpu(), self.first_temperature, 20, generator=rng).to(z.device)
        frame = first[:, None]
        for _ in range(3):
            logits = self.depth(z, frame, last_only=True)
            frame = torch.cat([frame, logits.argmax(-1, keepdim=True)], 1)
        return frame

    @torch.inference_mode()
    def stream(self, words, *, speaker_id=0, seed=SEED, available=None):
        """Consume an iterator of available word token lists and explicit final flags."""
        if self.training:
            raise RuntimeError("Use eval() for streaming")
        source = iter(words)
        rng = torch.Generator().manual_seed(seed)
        device = self.speakers.weight.device
        voice = self.speakers.weight[speaker_id][None, None]
        pe = positions(CAP, voice)
        prev = torch.full((1, 1, BOOKS), BOS, device=device, dtype=torch.long)
        increments = []
        past = frames = mem = None
        tokens = []
        received = 0
        complete = False
        policy = FocusStop(self.focus_stop)
        self.stream_stop = policy
        for t in range(CAP):
            q, past = cache_step(self.temporal, self.history(prev) + voice + pe[t], past)
            increments.append(F.relu(self.focus.step(q).float().squeeze(-1)))
            center = torch.cat(increments, 1).cumsum(1)[:, -1:]
            required = int(center.ceil().item()) + K + 1
            waits = 0
            while not complete and (received < required or (available is not None and available())):
                word, complete = next(source)
                assert word and word[-1] == 1 and all(p > 1 for p in word[:-1]) and len(word) > 1
                tokens.extend(word)
                received += len(word) - 1
                waits += 1
            if waits:
                mem = self.encode(torch.tensor([tokens], device=device), speaker_id)
            mixed, att = self.attend(q, mem, center, True)
            h, frames = cache_step(self.frames, mixed, frames)
            prev = self.choose(h[:, 0], rng)[:, None]
            end = bool(policy.decide(t, self.stop(h).reshape(1), complete, center[:, 0], received - 1))
            yield prev[0, 0], att[0, :, 0], end, waits
            if end:
                break
