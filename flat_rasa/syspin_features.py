"""Compute isolated training inputs for the SYSPIN subset. No TTS weight updates."""

import argparse
import itertools
import time

import numpy as np
import torch

from .syspin import OUT, ROOT, read, sha, write


def groups(ph):
    return [list(g) for keep, g in itertools.groupby(ph, lambda p: p != " ") if keep]


def selected():
    source = read(OUT / "source.json")
    return [r for r in source["rows"] if r["split"] != "review"], source["inventory"]


def align():
    from sentence_ctc import features, fit

    rows, vocab = selected()
    data = [
        dict(
            clip_id=r["clip_id"],
            split=r["split"],
            audio=r["audio"],
            audio_sha256=r["audio_sha256"],
            phones=groups(r["phonemes"]),
        )
        for r in rows
        if r["split"] == "train"
    ]
    assert all(r["split"] == "train" for r in data)
    result = fit(*features(data, vocab))
    result["source"] = sha(OUT / "source.json")
    write(OUT / "sentence-ctc.json", result)
    print("Training-only alignments", len(result["rows"]))


def encode():
    from streaming_tts.codec import MimiCodec

    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=4)
    rows, _ = selected()
    out = OUT / "codes"
    out.mkdir(exist_ok=True)
    start = time.monotonic()
    arrays = {}
    for j, r in enumerate(rows, 1):
        k = r["clip_id"]
        path = ROOT / r["audio"]
        assert sha(path) == r["audio_sha256"]
        cache = out / (r["audio_sha256"] + ".npy")
        receipt = cache.with_suffix(".json")
        if (
            cache.is_file()
            and receipt.is_file()
            and read(receipt) == dict(codec=codec.identity, sha=sha(cache))
        ):
            a = np.load(cache, allow_pickle=False)
        else:
            x, n = codec.encode(path, whole_clip=True)
            assert n == r["samples"]
            a = x.numpy().astype(np.int16)
            np.save(cache, a, allow_pickle=False)
            write(receipt, dict(codec=codec.identity, sha=sha(cache)))
        assert a.shape == ((r["samples"] + 1919) // 1920, 4) and 0 <= a.min() <= a.max() < 2048
        arrays[k] = a
        if j in (1, 10) or j % 100 == 0:
            print("Encoded", j, round(time.monotonic() - start, 1), flush=True)
    np.savez_compressed(OUT / "targets.tmp.npz", **arrays)
    (OUT / "targets.tmp.npz").replace(OUT / "targets.npz")
    write(
        OUT / "codec.json",
        dict(codec=codec.identity, sha=sha(OUT / "targets.npz"), source=sha(OUT / "source.json")),
    )
    print("Finished coding", len(arrays))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["align", "encode"])
    torch.set_num_threads(3)
    args = parser.parse_args()
    if args.task == "align":
        align()
    else:
        encode()
