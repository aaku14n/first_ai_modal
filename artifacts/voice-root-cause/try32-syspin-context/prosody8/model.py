"""Hindi Mimi 8, full-sentence phoneme encoding, causal scheduled-row feedback with a delayed acoustic stream."""

import math
from pauses import PauseHead

import torch
from torch import nn
from torch.nn import functional as F

FRAME,GAP,PAD=1920,1,0

WIDTH = 768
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


# Depth operates over codebook positions only. Frame and batch axes are folded
# together so even full attention cannot share acoustic IDs between frames.
D=512
DEPTH_HEADS=8
K=7
class ByBook(nn.Module):
    def __init__(self,x,y):
        super().__init__()
        self.w=nn.Parameter(torch.empty(K,x,y))
        nn.init.uniform_(self.w,-1/math.sqrt(x),1/math.sqrt(x))
    def forward(self,x):
        return torch.bmm(x,self.w[:len(x)])

class DepthBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=nn.RMSNorm(D,eps=1e-5)
        self.b=nn.RMSNorm(D,eps=1e-5)
        self.qkv=ByBook(D,D*3)
        self.out=ByBook(D,D)
        self.up=ByBook(D,2*1408)
        self.down=ByBook(1408,D)
    def forward(self,x):
        k,n,d=x.shape
        q,key,v=self.qkv(self.a(x)).reshape(k,n,3,DEPTH_HEADS,D//DEPTH_HEADS).permute(2,1,3,0,4).unbind(0)
        att=F.scaled_dot_product_attention(q,key,v,is_causal=True)
        x=x+self.out(att.permute(2,0,1,3).reshape(k,n,D))
        a,b=self.up(self.b(x)).chunk(2,-1)
        return x+self.down(F.silu(a)*b)

def draw(logits, temperature, k, rng):
    if not temperature:
        return logits.argmax(-1)
    a, idx = logits.float().topk(k, dim=-1)
    rank = torch.multinomial((a / temperature).softmax(-1), 1, generator=rng)
    return idx.gather(-1, rank).squeeze(-1)

class BookDepth(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=ByBook(WIDTH,D)
        self.core=nn.Sequential(*[DepthBlock() for _ in range(6)],nn.RMSNorm(D,eps=1e-5))
        self.embed=nn.Embedding(K*(SIZE+2),D)
        self.register_buffer('offset',(SIZE+2)*torch.arange(K)[:,None])
        self.out=ByBook(D,SIZE)
    def forward(self,fine,lead,targets=None):
        b,n,_=fine.shape
        context=self.project(fine.reshape(1,b*n,WIDTH).expand(K,-1,-1))
        prefix=lead.reshape(1,-1)
        assert targets is not None
        prefix=torch.cat([prefix,targets[:,:,1:7].clamp_min(0).reshape(b*n,6).T],0)
        logits=self.out(self.core(context+self.embed(prefix+self.offset)))
        return logits.transpose(0,1).reshape(b,n,K,SIZE)

    def step(self, state, lead, temp, top_k, rng):
        b = len(lead)
        projected = self.project(state.reshape(1,b,-1).expand(BOOKS-1,-1,-1))
        prefix = lead.view(1,-1)
        scores = []
        for k in range(BOOKS-1):
            hidden = self.core(projected[:k+1] + self.embed(prefix + self.offset[:k+1]))
            logit = hidden[-1] @ self.out.w[k]
            scores.append(logit)
            selected = draw(logit, temp, top_k, rng)
            prefix = torch.cat((prefix,selected[None]),0)
        return torch.stack(scores,1),prefix[1:].T

class SpeechModel(nn.Module):
    def __init__(self, phones, speaker_count, acoustic_delay=1):
        super().__init__()
        self.phones = nn.Embedding(phones + 2, WIDTH, padding_idx=PAD)

        def block():
            return nn.TransformerEncoderLayer(
                WIDTH, 12, 4 * WIDTH, dropout=0.2, activation="gelu", batch_first=True, norm_first=True
            )

        self.encoder = nn.TransformerEncoder(block(), 6, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)
        self.duration = nn.Sequential(nn.Linear(WIDTH, 96), nn.GELU(), nn.Linear(96, 1))
        # Neutral initialization: roughly 80 ms per phone and zero at word boundaries.
        self.register_buffer("prior", torch.tensor(math.log1p(8.0)))
        self.cross = nn.MultiheadAttention(WIDTH, 12, batch_first=True)
        self.frames = block()
        self.first = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, SIZE))
        if acoustic_delay not in (0, 1):
            raise ValueError("acoustic_delay must be 0 or 1")
        self.acoustic_delay = acoustic_delay
        self.BOS, self.END = SIZE, SIZE + 1
        self.speaker = nn.Embedding(speaker_count, WIDTH)
        self.history = nn.Embedding(BOOKS*(SIZE+2), WIDTH)
        self.register_buffer("book_offset", torch.arange(BOOKS)*(SIZE+2))
        self.flush = nn.Parameter(torch.randn(WIDTH)*0.02)
        self.temporal = nn.TransformerEncoder(block(), 12, norm=nn.LayerNorm(WIDTH),
                                              enable_nested_tensor=False)
        self.depth = BookDepth()
        self.pause = PauseHead(WIDTH)
        self.prosody = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,256),nn.GELU(),
                                     nn.Dropout(.2),nn.Linear(256,6))
        self.condition = nn.Linear(6,WIDTH,bias=False)
        # TransformerEncoder clones the first layer. Initialize each copy independently.
        for stack in (self.encoder, self.temporal):
            for layer in stack.layers:
                nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
                for linear in (layer.self_attn.out_proj, layer.linear1, layer.linear2):
                    nn.init.xavier_uniform_(linear.weight)
                    nn.init.zeros_(linear.bias)

    def schedule(self, codes, lengths):
        d = self.acoustic_delay
        b, t, k = codes.shape
        y = codes.new_full((b, t+d, k), self.BOS)
        y[:, :t, 0] = codes[:, :, 0]
        y[:, d:, 1:] = codes[:, :, 1:]
        step = torch.arange(t+d, device=codes.device)[None, :]
        y[:, :, 0].masked_fill_(step >= lengths[:, None], self.END)
        y[:, :, 1:].masked_fill_((step >= lengths[:, None]+d).unsqueeze(2), self.END)
        return y

    def unschedule(self, y, t):
        d = self.acoustic_delay
        return torch.cat((y[:, :t, :1], y[:, d:d+t, 1:]), dim=2)

    def temporal_states(self, text, prev):
        # All eight IDs from the preceding scheduled row enter the causal stack.
        hist = self.history(prev+self.book_offset).sum(2)/math.sqrt(BOOKS)
        n = prev.size(1)
        mask = torch.ones(n, n, dtype=torch.bool, device=prev.device).triu(1)
        return self.temporal(text[:, :n]+hist, mask=mask, is_causal=True)

    def corrupt_history(self, prev, probability):
        if not self.training or probability <= 0:
            return prev
        # One uniformly selected valid book per hit. Keep BOS and END intact.
        valid = prev < SIZE
        hits = torch.rand(prev.shape[:2], device=prev.device) < probability
        pick = torch.rand(prev.shape, device=prev.device).masked_fill(~valid, -1).argmax(-1)
        change = hits[..., None] & valid & F.one_hot(pick, BOOKS).bool()
        offset = torch.randint(1, SIZE, (*prev.shape[:2], 1), device=prev.device)
        return torch.where(change, (prev + offset) % SIZE, prev)

    def teacher(self, text, targets, corrupt=0.):
        prev = torch.full_like(targets, self.BOS)
        prev[:, 1:] = targets[:, :-1]
        states = self.temporal_states(text, self.corrupt_history(prev, corrupt))
        first = self.first(states)
        tail = self.depth(states, targets[:, :, 0], targets)
        return torch.cat((first.unsqueeze(2), tail), dim=2)

    @torch.no_grad()
    def rollout(self, text, lengths, temperature=0., top_k=50, generator=None, acoustic_temp=0., acoustic_seed=17):
        acoustic_rng=torch.Generator(device=text.device).manual_seed(acoustic_seed)
        b, steps = text.shape[:2]
        prev = lengths.new_full((b, steps+1, BOOKS), self.BOS)
        scores = []
        for s in range(steps):
            state = self.temporal_states(text, prev[:, :s+1])[:, -1:]
            first = self.first(state)
            if temperature > 0 and s < steps-self.acoustic_delay:
                logits, idx = first[:, 0].float().topk(top_k, dim=-1)
                sampled = torch.multinomial((logits/temperature).softmax(-1), 1, generator=generator)
                lead = idx.gather(1, sampled)
            else:
                lead = first.argmax(-1)
            lead = lead.masked_fill(s >= lengths[:, None], self.END)
            rest, chosen = self.depth.step(state,lead,acoustic_temp if s>=self.acoustic_delay else 0.,250,acoustic_rng)
            row = prev[:, s+1]
            row[:, 0] = lead[:, 0]
            if s >= self.acoustic_delay:
                row[:, 1:] = chosen
                row[:, 1:].masked_fill_((s >= lengths+self.acoustic_delay)[:, None], self.END)
            scores.append(torch.cat((first.unsqueeze(2),rest[:,None]), dim=2))
        return torch.cat(scores, dim=1), prev[:, 1:]

    def forward(self, tokens, speaker, samples=None, previous_codes=None, scheduled=False,
                corrupt=0., temperature=0., top_k=50, generator=None,
                marks=None, timing_info=False, pause_enabled=True,
                features=None, acoustic_temp=0., acoustic_seed=17):
        """Return code logits, predicted log durations, samples used, frame padding and code IDs."""
        pad = tokens.eq(PAD)
        phone = tokens.gt(GAP)
        x = self.phones(tokens) + self.speaker(speaker)[:,None]
        def causal(n):
            return torch.ones(n, n, device=tokens.device, dtype=torch.bool).triu(1)
        # The text is known up front. Only the audio history must remain causal.
        memory = self.encoder(x + positions(x.size(1), x), src_key_padding_mask=pad)
        log_ticks = self.duration(memory).squeeze(-1) + phone.float() * self.prior
        pause_pred = self.pause(memory, torch.zeros_like(tokens) if marks is None else marks)
        if samples is None:
            samples = self.predict_samples(tokens, log_ticks, pause_pred, pause_enabled)
        predicted = self.prosody(memory).float()
        # Unknown thirds and unvoiced F0 use predicted values. Never expose NaNs to the projection.
        values = predicted if features is None else torch.where(torch.isfinite(features),features,predicted.detach())
        memory = memory + self.condition(values.masked_fill(~phone.unsqueeze(-1),0))
        mix, frame_pad = frame_mix(samples)
        query = mix @ memory
        query = query + positions(query.size(1), query)
        context, _ = self.cross(query, memory, memory, key_padding_mask=pad, need_weights=False)
        h = self.frames(query + context, src_mask=causal(query.size(1)),
                        is_causal=True, src_key_padding_mask=frame_pad)
        t = h.shape[1]
        lengths = (~frame_pad).sum(1)
        d = self.acoustic_delay
        text = F.pad(h, (0,0,0,d))
        end = self.flush + self.speaker(speaker)
        s = torch.arange(t+d, device=h.device)[None, :]
        text = torch.where((s >= lengths[:, None])[:, :, None], end[:, None], text)
        if previous_codes is None:
            scores, rows = self.rollout(text, lengths, temperature, top_k, generator, acoustic_temp, acoustic_seed)
        else:
            rows = self.schedule(previous_codes, lengths)
            scores = self.teacher(text, rows, corrupt)
        if scheduled:
            packed = (scores, log_ticks, samples, frame_pad, rows)
            return (*packed, pause_pred, predicted) if timing_info else packed
        return self.unschedule(scores,t), log_ticks, samples, frame_pad, self.unschedule(rows,t)


    def predict_samples(self, tokens, log_ticks, pause_pred, pause_enabled=True):
        ticks = torch.expm1(log_ticks.float().clamp(0, math.log1p(150))).round().long()
        base = torch.maximum(ticks, 2 * tokens.gt(GAP).long()).masked_fill(tokens.eq(PAD), 0) * TICK
        return self.pause.apply_timing(tokens, base, pause_pred) if pause_enabled else base
