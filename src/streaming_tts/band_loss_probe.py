"""Candidate training term for the 24 kHz fourth-root spectrogram model.

For diagnosis only. This module is independent of live inference and the original scoring loss.
"""

import torch


def upper_detail_penalty(predicted, target, valid):
    """Return one auxiliary loss per clip on valid frames. Inputs are unscaled encoded magnitudes."""
    if predicted.ndim != 3 or predicted.shape != target.shape or predicted.size(-1) != 769:
        raise ValueError("Expected 24 kHz, 1536-point spectra with shape [batch, frames, 769]")
    if valid.shape != predicted.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected one boolean per frame")
    # The 4–8 kHz interval occupies bins 256..511. Keep both signs of the prediction error.
    x = predicted[..., 256:512].masked_fill(~valid[..., None], 0)
    y = target[..., 256:512].detach().masked_fill(~valid[..., None], 0)
    # A soft energy gate limits the influence of low-energy targets. For real, Hann-windowed
    # spectra, the sum of eighth powers approximates 0.75 times band mean-square amplitude.
    power = y.pow(8).sum(-1)
    active = power / (power + 0.75e-6)
    relative = (x - y).square().mean(-1) / (y.square().mean(-1) + 0.05 / 64)
    return (active * relative).sum(-1) / valid.sum(-1).clamp_min(1)
