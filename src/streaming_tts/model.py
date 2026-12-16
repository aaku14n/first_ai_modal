"""Small original prefix-conditioned model; no pretrained speech-generator weights."""

import math
import unicodedata
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    width: int = 384
    layers: int = 6
    heads: int = 6
    expansion: int = 4
    codebooks: int = 8
    cardinality: int = 2048
    max_text_bytes: int = 512
    max_reference_frames: int = 38
    max_audio_frames: int = 300
    use_reference: bool = True
    dropout: float = 0.0
    text_frontend: str = "bytes"
    text_vocabulary: tuple[str, ...] = ()
    text_conditioning: str = "prefix"
    text_encoder_layers: int = 4
    guidance_weight: float = 1.0
    guidance_bandwidth: float = 0.2
    guidance_layers: int = 3
    guidance_mode: str = "diagonal"
    # Training-only relative weights. Empty preserves old checkpoint behavior.
    # Head zero includes EOS; monitor EOS separately in weighting experiments.
    codebook_loss_weights: tuple[float, ...] = ()

    word_clock: bool = False
    history_dropout: float = 0.0
    speaker_count: int = 0
    min_phone_ticks: int = 1
    shared_frames: bool = False
    gaussian_phones: bool = False
    dual_word_heads: bool = False

    def __post_init__(self):
        flat = self.text_frontend == "hi_phones_flat_v1"
        if self.dual_word_heads and (not self.gaussian_phones or self.heads != 4):
            raise ValueError("Dual attention needs Gaussian shared timing and four heads")
        if flat and (self.text_conditioning != "cross_attention" or self.word_clock
                     or self.guidance_mode != "diagonal"):
            raise ValueError("Flat phonemes require cross-attention with no clock and only optional diagonal guidance")
        if self.gaussian_phones and not self.shared_frames:
            raise ValueError("Gaussian phonemes require shared frames")
        if self.shared_frames and self.guidance_mode != "phone_timing":
            raise ValueError("Shared frames require a phoneme clock")
        if type(self.min_phone_ticks) is not int or self.min_phone_ticks < 1 or (
            self.min_phone_ticks != 1 and self.guidance_mode != "phone_timing"
        ):
            raise ValueError("A positive phoneme tick minimum requires phone timing")
        if self.speaker_count < 0 or (self.speaker_count and not self.word_clock):
            raise ValueError("Speaker conditioning requires the word clock")
        if not 0 <= self.history_dropout <= 1 or (self.history_dropout and not (self.word_clock or flat)):
            raise ValueError("History masking requires the word clock or flat phones and a valid probability")
        if self.word_clock and (self.text_conditioning != "cross_attention" or self.text_frontend not in ("unicode", "hi_phones_v1")):
            raise ValueError("Word clock requires Unicode or phoneme cross-attention")
        object.__setattr__(self, "text_vocabulary", tuple(self.text_vocabulary))
        object.__setattr__(self, "codebook_loss_weights", tuple(self.codebook_loss_weights))
        if self.codebook_loss_weights and (len(self.codebook_loss_weights) != self.codebooks or
                any(not math.isfinite(w) or w <= 0 for w in self.codebook_loss_weights)):
            raise ValueError("Codebook loss weights must be finite positive values, one per codebook")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")
        if self.text_frontend == "hi_phones_v1" and not self.word_clock:
            raise ValueError("Hindi phonemes require a word clock")
        if self.text_frontend not in ("bytes", "unicode", "hi_phones_v1", "hi_phones_flat_v1"):
            raise ValueError("Unknown text frontend")
        if self.width % self.heads or self.width % 2:
            raise ValueError("Width must be even and divisible by attention heads")
        if min(self.layers, self.codebooks, self.cardinality) < 1:
            raise ValueError("Invalid model dimensions")
        if self.text_conditioning not in ("prefix", "cross_attention"):
            raise ValueError("Unknown text conditioning")
        if self.text_conditioning == "cross_attention" and self.use_reference:
            raise ValueError("Cross-attention experiment is text-only")
        if self.guidance_mode == "phone_timing" and not (self.word_clock and self.text_frontend == "hi_phones_v1"):
            raise ValueError("Phone timing requires Hindi phonemes and the word clock")
        if self.guidance_mode not in ("diagonal", "word_timing", "phone_timing"):
            raise ValueError("Unknown attention guidance")
        if self.guidance_mode == "word_timing" and (self.text_conditioning != "cross_attention" or self.text_frontend != "unicode"):
            raise ValueError("Word timing requires Unicode cross-attention")
        if self.text_encoder_layers < 1 or self.guidance_weight < 0 or self.guidance_bandwidth <= 0 or self.guidance_layers < 1:
            raise ValueError("Invalid text encoder/guidance configuration")


def text_ids(text: str, limit: int) -> list[int]:
    data = unicodedata.normalize("NFC", text.strip()).encode("utf-8")
    if not data or len(data) > limit:
        raise ValueError("Text is empty or exceeds the configured UTF-8 byte limit")
    return [b + 1 for b in data]


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads = cfg.heads
        self.dropout = cfg.dropout
        self.residual_dropout = nn.Dropout(cfg.dropout)
        self.norm1 = nn.LayerNorm(cfg.width)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, cfg.width * 3, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.ff = nn.Sequential(
            nn.Linear(cfg.width, cfg.width * cfg.expansion),
            nn.GELU(),
            nn.Linear(cfg.width * cfg.expansion, cfg.width),
        )
        if cfg.text_conditioning == "cross_attention":
            self.text_norm = nn.LayerNorm(cfg.width)
            self.cross = nn.MultiheadAttention(cfg.width, cfg.heads, dropout=cfg.dropout, batch_first=True)

    def forward(self, x: Tensor, cache=None, *, memory=None, text_padding=None, attention_sink=None, word_mask=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = [t.reshape(batch, length, self.heads, -1).transpose(1, 2) for t in (q, k, v)]
        if cache is not None:
            if length != 1:
                raise ValueError("Cached continuation must contain one frame")
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        # Full prefix is causal; a single appended query may read every cached position.
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None,
            dropout_p=self.dropout if self.training else 0.0)
        x = x + self.residual_dropout(self.out(attended.transpose(1, 2).reshape(batch, length, width)))
        if hasattr(self, "cross"):
            if memory is None:
                raise ValueError("Explicit text memory required")
            values, weights = self.cross(self.text_norm(x), memory, memory,
                key_padding_mask=text_padding, attn_mask=word_mask, need_weights=attention_sink is not None,
                average_attn_weights=False)
            x = x + self.residual_dropout(values)
            if attention_sink is not None:
                attention_sink.append(weights)
        return x + self.residual_dropout(self.ff(self.norm2(x))), (k, v)


class FrameGenerator(nn.Module):
    """Causal temporal transformer plus within-frame autoregressive codebook head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        from .text_frontend import build_frontend
        self.frontend = build_frontend(cfg.text_frontend, cfg.text_vocabulary)
        self.text = nn.Embedding(self.frontend.vocab_size, cfg.width)
        self.embedding_dropout = nn.Dropout(cfg.dropout)
        self.special = nn.Embedding(4, cfg.width)
        self.audio = nn.ModuleList(nn.Embedding(cfg.cardinality, cfg.width) for _ in range(cfg.codebooks))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.depth = nn.GRUCell(cfg.width, cfg.width)
        self.heads = nn.ModuleList(
            nn.Linear(cfg.width, cfg.cardinality + (q == 0)) for q in range(cfg.codebooks)
        )
        if cfg.text_conditioning == "cross_attention":
            # No pretrained weights. Independent layers; explicit padding on bidirectional text attention.
            self.text_encoder = nn.ModuleList(nn.TransformerEncoderLayer(
                cfg.width, cfg.heads, cfg.width * cfg.expansion, cfg.dropout,
                activation="gelu", batch_first=True, norm_first=True)
                for _ in range(cfg.text_encoder_layers))
            self.text_encoder_norm = nn.LayerNorm(cfg.width)
        if cfg.word_clock:
            from .word_clock import WordClock
            if cfg.shared_frames:
                from .shared_clock import SharedClock
                self.clock = SharedClock(cfg.width, cfg.heads, cfg.min_phone_ticks, cfg.gaussian_phones,
                                         dual=cfg.dual_word_heads)
            elif cfg.guidance_mode == "phone_timing":
                from .phone_clock import PhoneClock
                self.clock = PhoneClock(cfg.width, cfg.heads, cfg.min_phone_ticks)
            else:
                self.clock = WordClock(cfg.width, cfg.heads)
            if cfg.speaker_count:
                self.speakers = nn.Embedding(cfg.speaker_count, cfg.width)
                nn.init.normal_(self.speakers.weight, std=0.25)

    def position_encoding(self, length, offset=0):
        positions = torch.arange(offset, offset + length, device=self.device, dtype=torch.float32)
        frequencies = torch.exp(torch.arange(0, self.cfg.width, 2, device=self.device)
                                * (-math.log(10000) / self.cfg.width))
        phase = positions[:, None] * frequencies[None, :]
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)

    def encode_text(self, texts):
        ids = [torch.tensor(self.frontend.encode(t, self.cfg.max_text_bytes), device=self.device) for t in texts]
        lengths = torch.tensor([len(t) for t in ids], device=self.device)
        tokens = nn.utils.rnn.pad_sequence(ids, batch_first=True)
        padding = torch.arange(tokens.shape[1], device=self.device)[None] >= lengths[:, None]
        memory = self.embedding_dropout(self.text(tokens) + self.position_encoding(tokens.shape[1]).to(self.text.weight.dtype))
        for layer in self.text_encoder:
            memory = layer(memory, src_key_padding_mask=padding)
        return self.text_encoder_norm(memory), padding

    @property
    def device(self):
        return self.text.weight.device

    def frame_embedding(self, codes: Tensor) -> Tensor:
        return sum(e(codes[..., q]) for q, e in enumerate(self.audio)) / math.sqrt(self.cfg.codebooks)

    def prefix(self, text: str, reference: Tensor | None) -> Tensor:
        if self.cfg.text_conditioning == "cross_attention":
            self.frontend.encode(text, self.cfg.max_text_bytes)  # Validate even when text is encoded separately.
            return self.special.weight[3:4]
        if not self.cfg.use_reference:
            ids = torch.tensor(self.frontend.encode(text, self.cfg.max_text_bytes), device=self.device)
            s = self.special.weight
            return torch.cat((s[0:1], self.text(ids), s[1:2], s[3:4]))
        if reference is None or reference.ndim != 2 or reference.shape[1] != self.cfg.codebooks or not len(reference):
            raise ValueError("Reference must be nonempty [frames, codebooks]")
        ids = torch.tensor(self.frontend.encode(text, self.cfg.max_text_bytes), device=self.device)
        ref = reference[: self.cfg.max_reference_frames].to(self.device)
        s = self.special.weight
        return torch.cat((s[0:1], self.text(ids), s[1:2], self.frame_embedding(ref), s[2:3], s[3:4]))

    def temporal(self, x: Tensor, caches=None, offset=0, *, memory=None, text_padding=None, attention_sink=None, word_mask=None):
        positions = torch.arange(offset, offset + x.shape[1], device=x.device, dtype=torch.float32)
        frequencies = torch.exp(
            torch.arange(0, self.cfg.width, 2, device=x.device) * (-math.log(10000) / self.cfg.width)
        )
        phase = positions[:, None] * frequencies[None, :]
        pe = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)
        x = self.embedding_dropout(x + pe.to(x.dtype))
        output_cache = []
        for i, block in enumerate(self.blocks):
            sink = attention_sink if i >= self.cfg.layers - self.cfg.guidance_layers else None
            x, cache = block(x, None if caches is None else caches[i], memory=memory,
                            text_padding=text_padding, attention_sink=sink, word_mask=word_mask)
            output_cache.append(cache)
        return self.norm(x), output_cache

    def loss(self, text: str, reference: Tensor, target: Tensor) -> Tensor:
        """Teacher forcing is shifted in time AND across residual codebooks."""
        if self.cfg.text_conditioning == "cross_attention":
            return self.loss_batch([text], [reference], [target])
        target = target.to(self.device)
        if target.ndim != 2 or target.shape[1] != self.cfg.codebooks or not len(target):
            raise ValueError("Target must be nonempty [frames, codebooks]")
        if len(target) > self.cfg.max_audio_frames:
            raise ValueError("Target exceeds maximum frames; do not silently truncate transcript")
        prefix = self.prefix(text, reference)
        inputs = torch.cat((prefix, self.frame_embedding(target)))
        hidden, _ = self.temporal(inputs[None])
        # Audio BOS predicts frame 0; final target frame predicts EOS.
        hidden = hidden[0, len(prefix) - 1 :]
        first_targets = torch.cat((target[:, 0], target.new_tensor([self.cfg.cardinality])))
        losses = [F.cross_entropy(self.heads[0](hidden), first_targets)]
        state = hidden[:-1]
        for q in range(1, self.cfg.codebooks):
            state = self.depth(self.audio[q - 1](target[:, q - 1]), state)
            losses.append(F.cross_entropy(self.heads[q](state), target[:, q]))
        return self.combine_codebook_losses(losses)

    def combine_codebook_losses(self, losses):
        """Normalize relative training weights; evaluation remains comparable."""
        if self.training and self.cfg.codebook_loss_weights:
            weights = self.cfg.codebook_loss_weights
            return sum(w * loss for w, loss in zip(weights, losses, strict=True)) / sum(weights)
        return sum(losses) / self.cfg.codebooks

    def loss_batch(self, texts: list[str], references: list[Tensor], targets: list[Tensor], *, return_stats=False, timing_targets=None, word_counts=None, phone_ticks=None, phone_peaks=None, speaker_ids=None, measure_codes=False, shared_target=None):
        """Right-padded causal batch; preserve the existing equal-per-clip objective.

        Padding is only after each complete prefix/audio sequence. Valid causal
        positions cannot attend to it. Padded head targets are explicitly ignored.
        """
        flat = self.cfg.text_frontend == "hi_phones_flat_v1"
        if flat and any(x is not None for x in (timing_targets, word_counts, phone_ticks, phone_peaks, shared_target)):
            raise ValueError("Flat phoneme batches cannot include timing labels")
        if self.cfg.shared_frames != (shared_target is not None):
            raise ValueError("Expected shared timing labels only for shared-frame training")
        if phone_peaks is not None and self.cfg.guidance_mode != "phone_timing":
            raise ValueError("Phone peaks require phone timing")
        if not texts or len(texts) != len(references) or len(texts) != len(targets):
            raise ValueError("Batch requires equally sized nonempty input lists")
        targets = [target.to(self.device) for target in targets]
        for target in targets:
            if target.ndim != 2 or target.shape[1] != self.cfg.codebooks or not len(target):
                raise ValueError("Target must be nonempty [frames, codebooks]")
            if len(target) > self.cfg.max_audio_frames:
                raise ValueError("Target exceeds maximum frames; do not truncate")
        prefixes = [self.prefix(text, ref) for text, ref in zip(texts, references, strict=True)]
        sequences = [torch.cat((prefix, self.frame_embedding(target)))
                     for prefix, target in zip(prefixes, targets, strict=True)]
        padded = nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        attention = []
        if self.cfg.word_clock:
            from .word_clock import drop_history
            pooled, estimate, words, memory, owners = self.clock.encode(self, texts, speaker_ids)
            if self.cfg.shared_frames:
                if word_counts is not None or phone_ticks is not None:
                    raise ValueError("Whole word windows cannot be combined with shared frames")
                memory, hint, mask, clock_loss = self.clock.prepare_batch(
                    (pooled, estimate, words, memory, owners), list(map(len, targets)),
                    shared_target, phone_peaks)
            elif word_counts is None or list(map(len, words)) != list(map(len, word_counts)):
                raise ValueError("Expected one duration per word")
            elif self.cfg.guidance_mode == "phone_timing":
                hint, mask, clock_loss = self.clock.train_plan(
                    pooled, estimate, word_counts, targets, owners, memory, phone_ticks, phone_peaks)
            else:
                if phone_ticks is not None:
                    raise ValueError("Phone targets require phone timing")
                hint, mask, clock_loss = self.clock.supervised(pooled, estimate, word_counts, targets, owners)
            padded = drop_history(padded, self.cfg.history_dropout, self.training)
            hidden, _ = self.temporal(padded + hint, memory=memory, word_mask=mask,
                                      attention_sink=attention if self.cfg.dual_word_heads else None)
        else:
            memory, text_padding = self.encode_text(texts) if self.cfg.text_conditioning == "cross_attention" else (None, None)
            if flat:
                from .word_clock import drop_history
                padded = drop_history(padded, self.cfg.history_dropout, self.training)
            hidden, _ = self.temporal(padded, memory=memory, text_padding=text_padding,
                                      attention_sink=attention if memory is not None and
                                      (not flat or self.cfg.guidance_weight > 0) else None)
        lengths = torch.tensor([len(t) for t in targets], device=self.device)
        max_frames = max(len(t) for t in targets)
        positions = torch.arange(max_frames + 1, device=self.device)
        starts = torch.tensor([len(p) - 1 for p in prefixes], device=self.device)
        indices = (starts[:, None] + positions[None]).clamp_max(hidden.shape[1] - 1)
        acoustic = hidden.gather(1, indices[..., None].expand(-1, -1, self.cfg.width))
        codes = nn.utils.rnn.pad_sequence(targets, batch_first=True)
        first = codes.new_full((len(texts), max_frames + 1), -100)
        for i, target in enumerate(targets):
            first[i, :len(target)] = target[:, 0]
            first[i, len(target)] = self.cfg.cardinality
        logits = self.heads[0](acoustic)
        errors = F.cross_entropy(logits.flatten(0, 1), first.flatten(), reduction="none")
        total = (errors.reshape(len(texts), -1).sum(1) / (lengths + 1)).mean()
        codebook_losses = [total.detach()]
        objectives = [total]
        eos_logits = logits[torch.arange(len(texts), device=self.device), lengths]
        eos_loss = F.cross_entropy(eos_logits, lengths.new_full(lengths.shape, self.cfg.cardinality)).detach()
        state = acoustic[:, :-1].reshape(-1, self.cfg.width)
        valid = positions[:-1][None] < lengths[:, None]
        if measure_codes:
            correct = [((logits[:, :-1].detach().argmax(-1) == codes[..., 0]) & valid).sum()]
        for q in range(1, self.cfg.codebooks):
            state = self.depth(self.audio[q - 1](codes[..., q - 1]).reshape(-1, self.cfg.width), state)
            target = codes[..., q].masked_fill(~valid, -100)
            depth_logits = self.heads[q](state)
            if measure_codes:
                correct.append((depth_logits.detach().argmax(-1) == target.flatten()).sum())
            errors = F.cross_entropy(depth_logits, target.flatten(), reduction="none")
            q_loss = (errors.reshape(len(texts), -1).sum(1) / lengths).mean()
            codebook_losses.append(q_loss.detach())
            objectives.append(q_loss)
        unweighted_audio_loss = sum(objectives) / self.cfg.codebooks
        result = self.combine_codebook_losses(objectives)
        audio_loss = result
        guide = result.new_zeros(())
        if self.cfg.word_clock:
            guide = clock_loss
            if self.training:
                result = result + self.cfg.guidance_weight * guide
        diagonal = result.new_zeros(())
        if self.cfg.dual_word_heads:
            from .shared_clock import dual_diagonal
            diagonal = dual_diagonal(attention, targets, words, owners, self.cfg.guidance_bandwidth)
            if self.training:
                result = result + diagonal
        elif attention:
            from .text_alignment import guided_attention_loss
            if self.cfg.guidance_mode == "word_timing":
                if timing_targets is None and self.training:
                    raise ValueError("Word-timing training requires bound timing targets")
                if timing_targets is not None:
                    from .word_timing import word_timing_loss
                    guide = word_timing_loss(attention, timing_targets, lengths, (~text_padding).sum(1))
            else:
                guide = guided_attention_loss(attention, lengths, (~text_padding).sum(1),
                                              self.cfg.guidance_bandwidth, per_row=flat)
            # Validation/model selection stays on the comparable audio+EOS objective.
            if self.training:
                result = result + self.cfg.guidance_weight * guide
        if return_stats:
            return result, {**({"code_hits": torch.stack(correct)} if measure_codes else {}), "codebook_losses": torch.stack(codebook_losses), "eos_loss": eos_loss,
                            "audio_loss": audio_loss.detach(), "guidance_loss": guide.detach(),
                            "unweighted_audio_loss": unweighted_audio_loss.detach(),
                            "diagonal_loss": diagonal.detach(), "guidance_objective": guide}
        return result

    def frames(self, text, reference, max_frames=None, temperature=0.0, *, metadata=None, speaker_id=None):
        """Restore caller's train/eval mode when exhausted or explicitly closed."""
        was_training = self.training
        self.eval()
        try:
            yield from self._frames(text, reference, max_frames, temperature, metadata=metadata, speaker_id=speaker_id)
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def _frames(self, text: str, reference: Tensor, max_frames: int | None = None, temperature=0.0, *, metadata=None, speaker_id=None):
        """Yield completed codec frames before subsequent frames are computed."""
        self.eval()
        limit = min(max_frames if max_frames is not None else self.cfg.max_audio_frames, self.cfg.max_audio_frames)
        if limit <= 0: raise ValueError("Frame limit must be positive")
        if metadata is not None: metadata.update(stop_reason="incomplete", frames=0, frame_limit=limit)
        prefix = self.prefix(text, reference)
        mask = hint = text_padding = None
        if self.cfg.word_clock:
            pooled, estimate, words, memory, owners = self.clock.encode(self, [text], None if speaker_id is None else [speaker_id])
            if self.cfg.shared_frames:
                memory, hint, mask, _, limit = self.clock.prepare(
                    (pooled, estimate, words, memory, owners), limit, metadata=metadata)
            else:
                counts = estimate[0].clamp(0, math.log(self.cfg.max_audio_frames)).exp().round().long().tolist()
                if sum(counts) > limit:
                    raise ValueError("Predicted duration exceeds the audio frame limit")
                if self.cfg.guidance_mode == "phone_timing":
                    hint, mask, ticks = self.clock.infer_plan(pooled, memory, owners, counts, limit)
                    if metadata is not None:
                        from .hindi_phones import phones
                        metadata.update(phone_ticks=ticks, tick_ms=10,
                                        phones=[list(phones(w)) for w in words[0]])
                else:
                    hint, mask = self.clock.plan(pooled, [counts], owners)
                limit = sum(counts)
                if metadata is not None:
                    metadata.update(clock_words=words[0], word_frames=counts, planned_frames=limit)
        else:
            memory, text_padding = self.encode_text([text]) if self.cfg.text_conditioning == "cross_attention" else (None, None)
        hidden, caches = self.temporal(prefix[None] if hint is None else prefix[None]+hint[:, :1],
                                       memory=memory, text_padding=text_padding,
                                       word_mask=None if mask is None else mask[:, :1])
        state = hidden[:, -1]
        position = len(prefix)
        for _ in range(limit):
            tokens = []
            depth = state
            for q, head in enumerate(self.heads):
                logits = head(depth)
                if q == 0 and self.cfg.word_clock:
                    # The predicted duration plan controls termination.
                    logits = logits[:, :self.cfg.cardinality]
                token = (
                    logits.argmax(-1)
                    if temperature <= 0
                    else torch.multinomial((logits / temperature).softmax(-1), 1).squeeze(-1)
                )
                if q == 0 and token.item() == self.cfg.cardinality:
                    if metadata is not None: metadata["stop_reason"] = "eos"
                    return
                tokens.append(token)
                if q + 1 < self.cfg.codebooks:
                    depth = self.depth(self.audio[q](token), depth)
            frame = torch.stack(tokens, dim=-1)
            if metadata is not None: metadata["frames"] += 1
            yield frame[0]
            if self.cfg.word_clock and position == limit:
                if metadata is not None:
                    metadata["stop_reason"] = "word_plan"
                return
            previous = self.frame_embedding(frame)[:, None]
            if hint is not None:
                previous = previous + hint[:, position:position+1]
            hidden, caches = self.temporal(previous, caches, position, memory=memory,
                                          text_padding=text_padding,
                                          word_mask=None if mask is None else mask[:, position:position+1])
            state = hidden[:, -1]
            position += 1
        if metadata is not None: metadata["stop_reason"] = "frame_cap"

    def description(self):
        return {
            "architecture": "text-cross-attention-depth-gru-v1" if self.cfg.text_conditioning == "cross_attention" else "prefix-temporal-transformer-depth-gru-v1",
            "config": asdict(self.cfg),
            "parameters": sum(p.numel() for p in self.parameters()),
            "pretrained_generator": False,
        }
