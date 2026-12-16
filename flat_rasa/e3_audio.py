"""Decode four-codebook E3 speech measurements and heatmap previews locally."""

import time

import numpy as np
import soundfile as sf
import torch

from streaming_tts.codec import MimiCodec

from .e3_speech import RUN
from .syspin import OUT, ROOT, read, write


@torch.inference_mode()
def decode(codec, a, path):
    assert a.ndim == 2 and a.shape[1] == 4 and len(a) > 0 and 0 <= a.min() <= a.max() < 2048
    codes = torch.tensor(a.T.copy(), dtype=torch.long)[None]
    pcm = codec.model.decode(codes)[0, 0].cpu().numpy()
    assert len(pcm) == 1920 * len(a) and np.isfinite(pcm).all()
    tmp = path.with_suffix(".pending.wav")
    sf.write(tmp, pcm, 24000, subtype="PCM_16")
    tmp.replace(path)


def watch():
    torch.set_num_threads(2)
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=4)
    info = read(RUN / "info.json")
    preview = [r["name"] for r in info["clips"]]
    keys = info["speech_keys"]
    out = RUN / "speech"
    out.mkdir(exist_ok=True)
    for sub in ["oracle", "preview-audio"]:
        (RUN / sub).mkdir(exist_ok=True)
    with np.load(OUT / "targets.npz") as src:
        refs = {k: src[k] for k in keys}
    for i, k in enumerate(preview):
        decode(codec, refs[k], RUN / "oracle" / f"r0-{i}.wav")
    for n in range(1, info["limit"] + 1):
        while True:
            status = read(RUN / "status.json") if (RUN / "status.json").exists() else {}
            if len(status.get("rounds", [])) >= n:
                break
            if status.get("state") == "paused":
                return
            time.sleep(2)
        for src, sub in [("pred", "preview-audio"), ("oracle", "oracle")]:
            with np.load(RUN / f"{src}-{n}.npz") as z:
                for i, k in enumerate(preview):
                    decode(codec, z[k], RUN / sub / f"r{n}-{i}.wav")
        if n not in info["speech_rounds"]:
            continue
        for mode in ["oracle", "free"]:
            with np.load(RUN / f"{mode}20-{n}.npz") as z:
                assert set(z.files) == set(keys)
                for i, k in enumerate(keys):
                    if mode == "oracle":
                        np.testing.assert_array_equal(z[k][:, 0], refs[k][:, 0])
                    decode(codec, z[k], out / f"{mode}-{n}-{i}.wav")
        write(out / f"ready-{n}.json", dict(round=n, keys=keys))


if __name__ == "__main__":
    watch()
