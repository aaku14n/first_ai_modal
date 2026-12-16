"""Training-only harmonic supervision for fourth-root STFTs, 24 kHz, 64 ms Hann, 10 ms hop."""

import numpy as np
import torch


def harmonic_guide(audio):
    """Estimate a period from low frequencies. No gradient or synthesis dependency."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or len(x) < 1536 or not np.isfinite(x).all():
        raise ValueError("Expected a finite mono training signal")
    freq = np.fft.rfftfreq(len(x), 1 / 24000)
    y = np.fft.irfft(np.fft.rfft(x) * np.exp(-0.5 * (freq / 500) ** 2), len(x))
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, 600), 1200)[::240].copy()
    frames -= frames.mean(1, keepdims=True)
    lags = np.arange(67, 346)
    corr = np.fft.irfft(abs(np.fft.rfft(frames, 2400)) ** 2, 2400)[:, lags]
    sq = np.pad((frames**2).cumsum(1), ((0, 0), (1, 0)))
    corr /= np.sqrt(np.maximum(1e-24, sq[:, 1200 - lags] * (sq[:, [-1]] - sq[:, lags])))
    mid = corr[:, 1:-1]
    peaks = (mid >= corr[:, :-2]) & (mid >= corr[:, 2:]) & (mid >= mid.max(1, keepdims=True) - 0.04)
    i = np.where(peaks.any(1), peaks.argmax(1), mid.argmax(1)) + 1
    ix = np.arange(len(i))
    a, b, c = corr[ix, i - 1], corr[ix, i], corr[ix, i + 1]
    period = lags[i] + np.clip(0.5 * (c - a) / np.maximum(2 * b - a - c, 1e-10), -0.5, 0.5)
    centers = ix * 240
    active = (centers >= 600) & (centers + 600 <= len(x)) & (sq[:, -1] / 1200 > 1e-5)
    confidence = np.clip((b - 0.75) / 0.15, 0, 1) * active
    comb = np.cos(2 * np.pi / 1536 * period[:, None] * np.arange(256))
    return torch.from_numpy(np.column_stack((comb, confidence)).astype("float32"))


def harmonic_loss(pred, target, guide, valid):
    """Match periodic strength at the reference period and relative harmonic amplitudes.

    Split into two bands so the fundamental cannot mask weak upper partials.
    Broadband or unvoiced frames keep only the existing acoustic losses.
    """
    if (
        pred.ndim != 3
        or pred.shape != target.shape
        or pred.size(-1) != 769
        or guide.shape != (*pred.shape[:2], 257)
        or valid.shape != pred.shape[:2]
        or valid.dtype != torch.bool
    ):
        raise ValueError("Mismatched 24 kHz harmonic supervision")
    g = guide.detach().masked_fill(~valid[..., None], 0.0)

    def band(start, stop):
        def components(z):
            amp = z[..., start:stop].masked_fill(~valid[..., None], 0.0).pow(4)
            p = amp.square()
            power = p.sum(-1)
            denom = power + 1.0e-7
            period_score = (p * g[..., start:stop]).sum(-1) / denom
            shape = amp * torch.rsqrt(denom).unsqueeze(-1)
            return period_score, shape, power

        s, h, _ = components(pred)
        ref, expected, energy = components(target.detach())
        weights = g[..., -1] * energy / (energy + 3.0e-6)
        error = (s - ref).square() + 0.25 * (h - expected).square().sum(-1)
        return (weights * error).sum(1) / weights.sum(1).clamp_min(1.0)

    return 0.4 * band(5, 64) + 0.6 * band(64, 256)
