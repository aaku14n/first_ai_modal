"""Cache frozen Mimi encodings without fitting models or joining candidate splits."""

import time

import numpy as np
import torch

from streaming_tts.codec import MimiCodec

from .e3_audio import decode
from .e4_prepare import OUT, ROOT, read, sha, write


def encode(source=OUT / "staged.json", output=OUT):
    torch.set_num_threads(2)
    rows = read(source)["rows"]
    entries = {r["clip_id"]: r for r in rows if r["split"] in ("train", "validation")}
    assert not set(entries).intersection(read(OUT / "validation/test-reserved.json"))
    keys = read(OUT / "validation/panel-ids.json")[:3]
    order = keys + sorted(set(entries) - set(keys))
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=8)
    folder = OUT / "codes8"
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    result = {}
    for i, k in enumerate(order, 1):
        row = entries[k]
        f = ROOT / row["audio"]
        assert sha(f) == row["audio_sha256"]
        dst = folder / (row["audio_sha256"] + ".npy")
        cert = dst.with_suffix(".json")
        if dst.exists() and cert.exists() and read(cert) == dict(codec=codec.identity, sha=sha(dst)):
            a = np.load(dst, allow_pickle=False)
        else:
            seq, n = codec.encode(f, whole_clip=True)
            assert n == row["samples"]
            a = seq.numpy().astype(np.int16)
            tmp = dst.with_suffix(".tmp.npy")
            np.save(tmp, a, allow_pickle=False)
            tmp.replace(dst)
            write(cert, dict(codec=codec.identity, sha=sha(dst)))
        assert a.shape == ((row["samples"] + 1919) // 1920, 8) and 0 <= a.min() <= a.max() < 2048
        result[k] = a
        if k in keys and output == OUT:
            decode(codec, a[:, :4], OUT / "validation" / f"check-{i}-4.wav")
            with torch.inference_mode():
                import soundfile as sf

                pcm = codec.model.decode(torch.tensor(a.T.copy(), dtype=torch.long)[None])[0, 0].cpu().numpy()
                assert len(pcm) == len(a) * 1920 and np.isfinite(pcm).all()
                sf.write(OUT / "validation" / f"check-{i}-8.wav", pcm, 24000, subtype="PCM_16")
        if i <= 3 or i % 50 == 0 or i == len(order):
            status = dict(complete=i, total=len(order), seconds=time.monotonic() - start)
            write(output / "encoding-progress.json", status)
            print(status, flush=True)
    tmp = output / "staged8.tmp.npz"
    np.savez_compressed(tmp, **result)
    tmp.replace(output / "staged8.npz")
    write(
        output / "staged8.json",
        dict(codec=codec.identity, sha=sha(output / "staged8.npz"), source=sha(source)),
    )


if __name__ == "__main__":
    encode()
