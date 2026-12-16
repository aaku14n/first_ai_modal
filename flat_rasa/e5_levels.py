"""Peak-constrained per-clip level adjustment."""

import hashlib

import numpy as np

LIMIT = 10 ** (-1 / 20)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def normalize(y):
    if y.ndim != 1 or not np.isfinite(y).all() or not len(y):
        raise ValueError("Invalid waveform")
    peak = float(abs(y).max())
    if not peak:
        raise ValueError("Silent clip")
    rms = np.sqrt(np.mean(y.astype(float) ** 2))
    scale = min(0.1 / rms, (LIMIT - 1e-6) / peak)
    if rms >= 0.1:
        scale = min(scale, 1.0)
    x = y * np.float32(scale)
    assert np.isfinite(x).all() and max(abs(x.min()), abs(x.max())) <= LIMIT
    return x, dict(
        gain_db=float(20 * np.log10(scale)),
        rms_db=float(20 * np.log10(np.sqrt(np.mean(x.astype(float) ** 2)))),
        peak_db=float(20 * np.log10(float(abs(x).max()))),
        peak_limited=bool(0.1 / rms > scale),
    )
