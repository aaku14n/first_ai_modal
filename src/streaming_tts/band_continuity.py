"""Match signed 10 ms energy changes in the speech band, without suppressing onsets."""
import math

import torch
from torch.nn import functional as F


def mid_power(x):
    # 24 kHz, 1536 FFT, 15.625 Hz/bin. The predicted features are fourth-root magnitudes.
    return x[..., 64:256].pow(8).sum(-1)


def signed_change(power):
    # Smooth floor at approximately -60 dBFS for a Hann-windowed signal.
    db = (10.0 / math.log(10.0)) * torch.log(power + 0.75e-6)
    return db[:, 1:] - db[:, :-1]


def continuity_penalty(prediction, target, valid):
    """One loss per utterance, scaled to six dB. Only adjacent valid frames count."""
    if prediction.ndim != 3 or prediction.shape != target.shape or prediction.size(-1) != 769:
        raise ValueError("Expected 24 kHz spectra with 769 bins")
    if valid.shape != prediction.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Expected a boolean frame mask")
    p = mid_power(prediction.masked_fill(~valid[..., None], 0.0))
    r = mid_power(target.detach().masked_fill(~valid[..., None], 0.0))
    # Retain attacks and releases. Downweight pairs where both frames are quiet.
    activity = r[:, 1:] + r[:, :-1]
    weights = activity / (activity + 1.5e-5) * (valid[:, 1:] & valid[:, :-1])
    error = F.smooth_l1_loss(signed_change(p) / 6, signed_change(r) / 6, reduction="none")
    return (weights * error).sum(1) / weights.sum(1).clamp_min(1)
