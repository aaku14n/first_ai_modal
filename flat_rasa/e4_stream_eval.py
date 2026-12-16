"""Streaming E4 panel evaluation. Run on the Mac CPU with incremental Mimi decoding."""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from streaming_tts.codec import MimiCodec

from .e3_audio import decode
from .e4_batch1 import B as DATA
from .e4_model import StreamingModel
from .e4_plan import SETTINGS
from .e4_prepare import OUT, ROOT, read, sha, write
from .e4_quality import table
from .model import SEED


def words(x):
    result = []
    start = 0
    for i, t in enumerate(x):
        if t == 1:
            result.append(x[start : i + 1])
            start = i + 1
    assert start == len(x)
    return result


@torch.inference_mode()
def measure(model, codec, tokens, gap, seed, speaker_id):
    parts = words(tokens)
    received = 0
    blocked = 0.0

    def ready():
        return received < len(parts) and time.perf_counter() - start >= received * gap

    def source():
        nonlocal blocked, received
        for word in parts:
            delay = start + received * gap - time.perf_counter()
            if delay > 0:
                tick = time.perf_counter()
                time.sleep(delay)
                blocked += time.perf_counter() - tick
            received += 1
            yield word, received == len(parts)

    codes = []
    generated_end = False

    def frames():
        nonlocal generated_end
        for frame, _, end, _ in model.stream(source(), speaker_id=speaker_id, seed=seed, available=ready):
            codes.append(frame)
            generated_end = end
            yield frame

    stalls = []
    pcm = []
    compute = []
    waited = 0
    deadline = 0
    last_wait = 0.0
    last = start = time.perf_counter()
    for a in codec.decode_frames(frames()):
        now = time.perf_counter()
        assert len(a) == 1920
        wait = blocked - last_wait
        waited += int(wait > 0)
        compute.append((now - last - wait) * 1000)
        if not pcm:
            first = (now - start) * 1000
        elif now > deadline:
            stalls.append(now - deadline)
        deadline = max(now, deadline) + 0.08
        last = now
        last_wait = blocked
        pcm.append(a)
    return (
        torch.stack(codes),
        np.concatenate(pcm),
        dict(
            first_ms=first,
            mean_ms=float(np.mean(compute)),
            p95_ms=float(np.percentile(compute, 95)),
            rtf=sum(compute) / (80 * len(pcm)),
            stalls=len(stalls),
            stall_ms=sum(stalls) * 1000,
            waits=waited,
            wait_ms=blocked * 1000,
            frames=len(pcm),
            frame_cap=not generated_end,
            received_words=received,
            total_words=len(parts),
        ),
    )


@torch.inference_mode()
def render(checkpoint, folder):
    torch.set_num_threads(3)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["arm"] == "e4"
    source = read(DATA / "source.json")
    rows = {r["clip_id"]: r for r in source["rows"] if r["split"] == "validation"}
    keys = read(OUT / "validation/panel-ids.json")[:15]
    assert keys == state["info"]["speech_keys"][:15] and state["vocab"] == source["vocab"]
    model = StreamingModel(len(state["vocab"]))
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=4)
    folder.mkdir(exist_ok=False, parents=True)
    modes = SETTINGS["evaluation"]["modes"]
    measure(model, codec, rows[keys[0]]["phone_ids"], 0, SEED, 0)
    lengths, latency = [], []
    with np.load(DATA / "targets4.npz", allow_pickle=False) as archive:
        for i, k in enumerate(keys):
            row = rows[k]
            tokens = row["phone_ids"]
            sid = row["speaker_id"]
            x = torch.tensor([tokens])
            y = torch.from_numpy(archive[k]).long()[None]
            predicted = model(x, y, speaker_id=sid)[0].argmax(-1)
            hits = (predicted == y).float().mean((0, 1)) * 100
            versions = {
                "REF": y[0],
                "TF": torch.cat([y[:, :, :1], predicted[:, :, 1:]], 2)[0],
                "O-greedy": model.generate(x, speaker_id=sid, real_first=y[:, :, 0])[0][0],
            }
            for mode in modes:
                f = folder / f"{mode}-{i:02}.wav"
                capped = False
                if mode in versions:
                    arr = versions[mode]
                    decode(codec, arr.numpy(), f)
                else:
                    gap = 0.06 if mode == "stream-60ms" else 0.0
                    arr, pcm, record = measure(model, codec, tokens, gap, SEED + i, sid)
                    sf.write(f, pcm, 24000, subtype="PCM_16")
                    capped = record["frame_cap"]
                    latency.append(dict(mode=mode, clip_id=k, speaker_id=sid, device="cpu", **record))
                    if i < 3 and not gap:
                        uncached = model.generate(x, seed=SEED + i, speaker_id=sid, cached=False)[0][0]
                        assert torch.equal(arr, uncached), f"KV mismatch for {k}"
                lengths.append(
                    dict(
                        mode=mode,
                        clip_id=k,
                        speaker_id=sid,
                        real_frames=y.size(1),
                        frames=len(arr),
                        absolute_length_error_s=abs(len(arr) - y.size(1)) * 0.08,
                        stop_offset_s=(len(arr) - y.size(1)) * 0.08,
                        capped=capped,
                        **{f"tf_accuracy_{j + 1}": float(v) for j, v in enumerate(hits)},
                    )
                )
            print("Measured", i + 1, flush=True)
    table(folder / "latency.csv", latency)
    table(folder / "lengths.csv", lengths)
    summary = []
    for mode in ["stream-full", "stream-60ms"]:
        group = [r for r in latency if r["mode"] == mode]
        summary.append(
            dict(
                mode=mode,
                speaker_id=0,
                device="cpu",
                **{
                    "avg_" + k: float(np.mean([r[k] for r in group]))
                    for k in (
                        "first_ms",
                        "mean_ms",
                        "p95_ms",
                        "rtf",
                        "stalls",
                        "stall_ms",
                        "waits",
                        "wait_ms",
                    )
                },
            )
        )
    table(folder / "latency-summary.csv", summary)
    write(
        folder / "manifest.json",
        dict(checkpoint=sha(checkpoint), round=state["epoch"], keys=keys, modes=modes),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    render(args.checkpoint, args.folder)
