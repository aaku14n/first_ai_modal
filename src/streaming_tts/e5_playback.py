"""E5 output gain. Keep training, codec and ASR input levels unchanged."""

import io

import numpy as np
import soundfile as sf

GAIN_DB = 14.0
# Soft knee affects only high peaks. Sample-wise mapping adds no lookahead.
KNEE, CEILING = 0.75, 0.89


def output_frame(pcm):
    x = np.asarray(pcm, dtype=np.float32) * np.float32(10 ** (GAIN_DB / 20))
    if not np.isfinite(x).all():
        raise ValueError("Invalid audio")
    hot = np.abs(x) > KNEE
    u = np.abs(x[hot])
    x[hot] = np.sign(x[hot]) * (KNEE + (CEILING - KNEE) * np.tanh((u - KNEE) / (CEILING - KNEE)))
    return x


def playback_wav(data):
    x, rate = sf.read(io.BytesIO(data), dtype="float32")
    out = io.BytesIO()
    sf.write(out, output_frame(x), rate, format="WAV", subtype="PCM_16")
    return out.getvalue()
