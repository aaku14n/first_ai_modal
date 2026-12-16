"""Streaming E5 panel evaluation. Run on CPU or CUDA with incremental Mimi decoding."""

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from streaming_tts.codec import MimiCodec

from .e4_plan import SETTINGS
from .e4_prepare import ROOT, read, sha, write
from .e4_quality import table
from .e5_data import ROOT as DATA
from .e5_eval_metrics import QUESTIONS, pauses, pitch_slope
from .e5_eval_metrics import summary as pause_summary
from .e5_model import StreamingModel
from .e5_plan import ARMS
from .e5_punct import encode
from .e5_reference import decode, score_panel
from .model import SEED
from .train_e5 import load_checkpoint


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
def measure(
    model,
    codec,
    tokens,
    gap,
    seed,
    speaker_id,
    sentence_type=0,
    *,
    frame_limit=None,
    timings=None,
    output=None,
    delivery=None,
):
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
        for frame, _, end, _ in model.stream(
            source(), speaker_id=speaker_id, seed=seed, available=ready, sentence_type=sentence_type
        ):
            codes.append(frame)
            generated_end = end
            yield frame
            if frame_limit and len(codes) >= frame_limit:
                break

    stalls = []
    pcm = []
    compute = []
    waited = 0
    deadline = 0
    last_wait = 0.0
    last = start = time.perf_counter()
    for a in codec.decode_frames(frames()):
        if output is not None:
            a = output(a)
        now = time.perf_counter()
        if delivery is not None:
            delivery.append(((now - start) * 1000, blocked * 1000))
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
    if timings is not None:
        timings.extend(compute)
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
def render(checkpoint, folder, device="cpu", *, extended=False, panel_only=False):
    torch.set_num_threads(3)
    state = load_checkpoint(checkpoint)
    assert (
        state["arm"] in ARMS
        and state["arm"] == state["info"]["arm"]
        and state["info"]["initialization"] == "fresh"
        and state["info"]["manifest_sha256"] == sha(DATA / "source.json")
    )
    source = read(DATA / "source.json")
    rows = {r["clip_id"]: r for r in source["rows"] if r["split"] == "validation"}
    keys = read(DATA / "panel-ids.json")
    assert keys == state["info"]["speech_keys"][:15] and state["vocab"] == source["vocab"]
    arm = state["arm"]
    spec = ARMS[arm]
    model = StreamingModel(
        len(state["vocab"]), arm, width=state["info"]["model"]["width"], depth=state["info"]["model"]["depth"]
    )
    model.load_state_dict(state["model"], strict=True)
    model.first_temperature = 0.6
    from .e5_model import HalfPositionStop

    model.stop_policy = HalfPositionStop
    model.to(device).eval()
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", device=device, codebooks=spec["books"])
    folder.mkdir(exist_ok=False, parents=True)
    modes = sorted(
        SETTINGS["evaluation"]["modes"], key=lambda m: m not in ("REF", "stream-60ms", "stream-full")
    )
    measure(model, codec, rows[keys[0]]["runtime_ids"], 0, SEED, 0)
    lengths, latency = [], []
    pooled = {"stream-full": [], "stream-60ms": []}
    pauses_by_mode = {"stream-full": [], "stream-60ms": []}
    with np.load(DATA / spec["targets"], allow_pickle=False) as archive:
        for i, k in enumerate(keys):
            row = rows[k]
            tokens = row["runtime_ids"]
            # The streamed prompt never sees reference audio pauses.
            from .e5_gaps import guidance
            from .e5_punct import tokenize

            row = dict(row, **tokenize(row["text"], state["vocab"]))
            guidance(row)
            assert tokens == row["phone_ids"]
            sid = row["speaker_id"]
            q = row["sentence_type"]
            x = torch.tensor([tokens], device=device)
            y = torch.from_numpy(archive[k]).long()[None].to(device)
            predicted = model(x, y, sentence_type=q, speaker_id=sid)[0].argmax(-1)
            hits = (predicted == y).float().mean((0, 1)) * 100
            versions = {
                "REF": y[0],
                "TF": torch.cat([y[:, :, :1], predicted[:, :, 1:]], 2)[0],
                "O-greedy": model.generate(x, sentence_type=q, speaker_id=sid, real_first=y[:, :, 0])[0][0],
            }
            for mode in modes:
                f = folder / f"{mode}-{i:02}.wav"
                capped = False
                if mode in versions:
                    arr = versions[mode]
                    decode(codec, arr.cpu().numpy(), f)
                else:
                    gap = 0.06 if mode == "stream-60ms" else 0.0
                    delivery = []
                    arr, pcm, record = measure(
                        model,
                        codec,
                        tokens,
                        gap,
                        SEED + i,
                        sid,
                        0 if gap else q,
                        timings=pooled[mode],
                        delivery=delivery,
                    )
                    trace = torch.cat(model.stream_focus, 1)[0].cpu().numpy()
                    pauses_by_mode[mode].append(pauses(row, pcm, trace, True))
                    if device == "cuda":
                        from .e5_audible import annotate

                        record.update(annotate(pcm, delivery))
                    record.update(center=float(trace[-1]), last=sum(i > 1 for i in tokens) - 1)
                    if record["frame_cap"]:
                        table(
                            folder / f"capped-{mode}-{i:02}.csv",
                            [
                                dict(
                                    frame=t + 1,
                                    center=float(center),
                                    last=record["last"],
                                    threshold=record["last"] - 0.5,
                                )
                                for t, center in enumerate(trace)
                            ],
                        )
                    sf.write(
                        f, pcm * min(1.0, 0.999 / max(1e-8, float(abs(pcm).max()))), 24000, subtype="PCM_16"
                    )
                    capped = record["frame_cap"]
                    latency.append(
                        dict(mode=mode, clip_id=k, sentence_type=q, speaker_id=sid, device=device, **record)
                    )
                    if i < 3 and not gap and not extended:
                        uncached = model.generate(
                            x, seed=SEED + i, sentence_type=q, speaker_id=sid, cached=False
                        )[0][0]
                        assert torch.equal(arr, uncached), f"KV mismatch for {k}"
                lengths.append(
                    dict(
                        mode=mode,
                        clip_id=k,
                        sentence_type=q,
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
    for field in {k for row in latency for k in row}:
        for row in latency:
            row.setdefault(field, None)
    table(folder / "latency.csv", latency)
    table(folder / "lengths.csv", lengths)
    write(
        folder / "pauses.json",
        {k: dict(summary=pause_summary(v), clips=v) for k, v in pauses_by_mode.items()},
    )
    question_results = []
    for j, text in enumerate([] if extended else QUESTIONS):
        pair = {}
        for label, suffix, qid in (("question", "?", 1), ("statement", "।", 0)):
            tokens = encode(text + suffix, state["vocab"])
            _, pcm, record = measure(model, codec, tokens, 0, SEED + j, 0, qid)
            sf.write(folder / f"{label}-{j:02}.wav", pcm, 24000, subtype="PCM_16")
            pair[label] = pitch_slope(pcm)
            pair[label + "_cap"] = record["frame_cap"]
        pair["rise"] = bool(
            not pair["question_cap"]
            and not pair["statement_cap"]
            and pair["question"] is not None
            and pair["statement"] is not None
            and pair["question"] > max(0, pair["statement"])
        )
        question_results.append(dict(text=text, **pair))
    write(
        folder / "questions.json",
        dict(rising=sum(r["rise"] for r in question_results), pairs=question_results),
    )
    if extended and not panel_only:
        from .e5_prosody import run as prosody

        prosody(model, state["vocab"], codec, folder / "prosody")
        checks = read(folder / "prosody" / "summary.json")
        write(
            folder / "questions.json",
            dict(rising=float(np.mean([r["rising"] for r in checks.values()])), seeds=checks),
        )
    if panel_only:
        write(folder / "questions.json", dict(status="deferred", pairs=[]))
    summary = []
    for mode in ["stream-full", "stream-60ms"]:
        group = [r for r in latency if r["mode"] == mode]
        summary.append(
            dict(
                mode=mode,
                speaker_id=0,
                device=device,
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
    performance = {}
    for result in summary:
        mode = result["mode"]
        clips = [r for r in lengths if r["mode"] == mode]
        performance[mode] = dict(
            result,
            pooled_p95_ms=float(np.percentile(pooled[mode], 95)),
            pooled_rtf=float(np.mean(pooled[mode]) / 80),
            length_mae_seconds=float(np.mean([r["absolute_length_error_s"] for r in clips])),
            frame_caps=sum(int(r["capped"]) for r in clips),
        )
    for mode, report in performance.items():
        report["latency_pass"] = bool(
            report["avg_first_ms"] <= (150 if mode == "stream-full" else 300)
            and report["avg_mean_ms"] <= (40 if spec["books"] == 8 else 30)
            and report["pooled_p95_ms"] <= 60
            and report["pooled_rtf"] <= 0.4
            and report["avg_stalls"] == 0
        )
        if device == "cuda" and spec["books"] == 8 and mode == "stream-full":
            trial = read(DATA / "device-check.json")
            selected = next(
                r
                for r in trial["latency"]
                if r["width"] == model.width and r["depth"] == len(model.depth.net.layers)
            )
            report["baseline_p95_ms"] = selected["p95_ms"]
            report["within_20pct"] = bool(report["pooled_p95_ms"] <= 1.2 * selected["p95_ms"])
    if device == "cuda":
        for mode, info in performance.items():
            measured = [
                r["audible_ms"] for r in latency if r["mode"] == mode and r.get("audible_ms") is not None
            ]
            info.update(
                audible_clips=len(measured),
                first_audible_ms=float(np.mean(measured)) if measured else None,
                first_audible_p95_ms=float(np.percentile(measured, 95)) if measured else None,
            )
    write(folder / "performance.json", performance)
    write(
        folder / "manifest.json",
        dict(arm=arm, checkpoint=sha(checkpoint), round=state["epoch"], keys=keys, modes=modes),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--score", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    render(args.checkpoint, args.folder, args.device)
    if args.score:
        score_panel(args.folder)
