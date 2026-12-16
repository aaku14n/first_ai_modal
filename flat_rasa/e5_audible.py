"""Warm, host-local, batch-one delivery of speech from a trained GPU model."""

import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from e4_cloud.store import digest
from streaming_tts.codec import MimiCodec
from streaming_tts.e5_playback import output_frame

from .e5_model import FocusStop, HalfPositionStop, StreamingModel
from .e5_stream_eval import measure


def onset(y, db=-40):
    """First of three consecutive 10 ms windows above the output RMS threshold."""
    active = np.mean(y.astype(np.float64).reshape(-1, 240) ** 2, axis=1) >= 10 ** (db / 10)
    hits = np.flatnonzero(active[:-2] & active[1:-1] & active[2:])
    return int(hits[0]) if len(hits) else None


def idle():
    samples = []
    for i in range(24):
        time.sleep(1)
        value = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
                text=True,
            ).strip()
        )
        samples.append(value)
        if len(samples) >= 3 and max(samples[-3:]) <= 5:
            return samples[-3:]
    raise RuntimeError("Busy GPU")


def annotate(pcm, delivery):
    result = {"first_chunk_ms": delivery[0][0]}
    for threshold, label in [(-40, "audible"), (-35, "stronger")]:
        start = onset(pcm, threshold)
        if start is None:
            result[label + "_ms"] = None
            continue
        n = start // 8
        at, wait = delivery[n]
        result.update(
            {
                label + "_ms": at,
                label + "_compute_ms": at - wait,
                label + "_confirmed_ms": delivery[(start + 2) // 8][0],
                label + "_offset_ms": start * 10,
                label + "_chunk": n + 1,
            }
        )
    return result


def stats(rows, times):
    result = dict(
        utterances=len(rows),
        frames=len(times),
        mean_frame_ms=float(np.mean(times)),
        p95_frame_ms=float(np.percentile(times, 95)),
        stalls=sum(r["stalls"] for r in rows),
        caps=sum(r["frame_cap"] for r in rows),
    )
    for name in (
        "first_chunk_ms",
        "audible_ms",
        "audible_compute_ms",
        "audible_confirmed_ms",
        "audible_offset_ms",
        "stronger_ms",
    ):
        values = [r[name] for r in rows if r.get(name) is not None]
        if values:
            result[name] = dict(
                count=len(values),
                mean=float(np.mean(values)),
                median=float(np.median(values)),
                p95=float(np.percentile(values, 95)),
                worst=max(values),
            )
    result["first_chunk_audible"] = sum(r.get("audible_chunk") == 1 for r in rows)
    return result


@torch.inference_mode()
def check(probe, notify):
    device = torch.cuda.get_device_name(0)
    assert "A40" in device and len(probe["panel"]) == 15
    path = Path(probe["weights"])
    assert digest(path) == probe["source"]
    m = StreamingModel(probe["vocab"], "e5-base")
    from .train_e5 import load_checkpoint

    state = load_checkpoint(path)
    assert state["epoch"] == 39 and state["arm"] == "e5-base"
    m.load_state_dict(state["model"])
    del state
    m.eval().cuda()
    c = MimiCodec(Path("artifacts/mimi/receipt.json"), device="cuda", codebooks=4)
    notify(stage="warmup")
    measure(m, c, probe["panel"][0]["tokens"], 0, 314159, 0, output=output_frame)
    torch.cuda.synchronize()
    results = {}
    for title, temp, rule in [("strict", 0.8, FocusStop), ("half", 0.6, HalfPositionStop)]:
        m.first_temperature = temp
        m.stop_policy = rule
        for gap in [0.0, 0.060]:
            tag = title + ("-stream" if gap else "-ready")
            notify(stage=tag)
            utilization = idle()
            rows = []
            times = []
            for i, r in enumerate(probe["panel"]):
                delivery = []
                torch.cuda.synchronize()
                _, y, metrics = measure(
                    m,
                    c,
                    r["tokens"],
                    gap,
                    314159 + i,
                    0,
                    0 if gap else r["sentence"],
                    timings=times,
                    output=output_frame,
                    delivery=delivery,
                )
                assert len(delivery) == metrics["frames"]
                rows.append(dict(index=i, **metrics, **annotate(y, delivery)))
            results[tag] = dict(idle_gpu_util_pct=utilization, summary=stats(rows, times), clips=rows)
    notify(stage="complete", source=probe["source"], device=device, results=results)
