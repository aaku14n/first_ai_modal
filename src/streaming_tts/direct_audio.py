"""Serve a trained CharacterFrames model directly, with bounded waveform windows."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .scratch_spectrogram import reconstruct

HOP = 256


def blocks(spec, streaming=True, hop=HOP):
    """Keep the full predicted timing grid. Crossfade only at reconstruction boundaries."""
    total = len(spec) - 1
    if total < 1:
        raise ValueError("No predicted audio.")
    # Keep the reconstruction windows approximately constant in time when the hop changes.
    if hop <= 0:
        raise ValueError("Invalid hop")
    scale = (spec.shape[-1] - 1) / (2 * hop) if spec.ndim == 2 else 1
    if scale < 0.5:
        raise ValueError("Hop too large for window")
    kwargs = {"hop_length": hop} if scale != 1 else {}
    first, later, overlap, pad = [round(x * scale) for x in (24, 64, 4, 2)]
    if not streaming or total <= round(32 * scale):
        yield reconstruct(spec, representation="power", **kwargs)
        return
    start = 0
    pending = None
    while start < total:
        end = min(total, start + (first if not start else later))
        if total - end <= overlap + pad:
            end = total
        lo = max(0, start - pad)
        hi = min(total, end + overlap + pad)
        wave = reconstruct(spec[lo : hi + 1], representation="power", **kwargs)
        block = wave[(start - lo) * hop : (end - lo) * hop].clone()
        if pending is not None:
            ramp = torch.linspace(0, 1, overlap * hop)
            block[: len(ramp)] = pending * (1 - ramp) + block[: len(ramp)] * ramp
        if end < total:
            pending = wave[(end - lo) * hop : (end - lo + overlap) * hop].clone()
        yield block
        start = end


class DirectAudio:
    def __init__(self, model, cfg):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.rate = cfg.get("sample_rate", 16000)
        self.hop = cfg.get("hop_length", self.rate * 16 // 1000)
        self.packet_ms = cfg.get("packet_ms", 40)
        fft = cfg.get("n_fft", self.rate * 64 // 1000)
        if self.hop != self.rate * 16 // 1000 and (self.rate, self.hop, fft) != (24000, 240, 1536):
            raise ValueError("Unsupported audio frame spacing")
        if self.rate not in (16000, 24000, 48000) or model.head[-2].out_features != fft // 2 + 1:
            raise ValueError("Audio rate does not match model bins")
        self.ids = cfg["vocab"]
        self.vocab = set(self.ids)
        self.label = cfg["label"]
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="audio")
        self.lock = asyncio.Lock()

    def _render(self, text, mode):
        with torch.inference_mode():
            tokens = torch.tensor([self.ids[ch] for ch in text], device=self.device)
            spec = self.model.generate(tokens).cpu()
        samples = (len(spec) - 1) * self.hop
        for chunk in blocks(spec, mode == "window", self.hop):
            x = chunk.numpy()
            if not np.isfinite(x).all():
                raise ValueError("Audio contains invalid samples.")
            # Fixed gain across all windows. Never auto-normalize separate phrases.
            pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
            yield pcm, False, samples

    async def stream(self, text, mode):
        async with self.lock:
            iterator = self._render(text, mode)
            loop = asyncio.get_running_loop()
            while True:
                part = await loop.run_in_executor(self.executor, next, iterator, None)
                if part is None:
                    return
                yield part
