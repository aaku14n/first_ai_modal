"""Read-only, paired E5-base inference probes. No model or dataset mutation."""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from streaming_tts.codec import MimiCodec

from .e4_model import FocusStop
from .e4_prepare import OUT
from .e5_data import ROOT, digest, read
from .e5_eval_metrics import QUESTIONS
from .e5_model import StreamingModel
from .e5_stream_eval import measure
from .model import SEED
from .train_e5 import load_checkpoint, write

RUN = Path("artifacts/clean-tts/wiki-depth/e5/e5-base")
DEST = RUN / "before-main"
SEEDS = [SEED, SEED + 1000, SEED + 2000]
PAIRS = QUESTIONS + [
    "क्या तुमने खाना खा लिया",
    "क्या कल छुट्टी है",
    "क्या आप मेरी बात सुन सकते हैं",
    "आज तुम घर पर हो",
    "क्या आज बारिश होगी",
    "बच्चे स्कूल गए हैं",
    "क्या यह दुकान खुली है",
    "क्या बस आ गई है",
    "तुम्हें चाय चाहिए",
    "वह अभी सो रहा है",
    "क्या तुम तैयार हो",
    "क्या मुझे यहाँ रुकना है",
    "तुम कल वापस आओगे",
    "आज बाजार खुला है",
    "क्या वह तुम्हारी किताब है",
    "आप दिल्ली जा रहे हैं",
    "क्या यह सही समय है",
    "तुमने दरवाजा बंद कर दिया",
    "क्या यहाँ कोई है",
    "तुमने उसे देखा",
]


def table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


class Trace(FocusStop):
    slack = 0.0

    def __init__(self, enabled):
        super().__init__(enabled)
        self.log = []

    def decide(self, frame, logits, complete, center, last):
        result = super().decide(frame, logits, complete, center, last - self.slack)
        c = float(center.item())
        target = float(last)
        self.log.append(
            dict(
                frame=frame + 1,
                seconds=(frame + 1) * 0.08,
                complete=bool(complete),
                center=c,
                last=target,
                gap=target - c,
                threshold=target - self.slack,
                eos_logit=float(logits.item()),
                forced=bool(self.forced.item()),
                stop=bool(result.item()),
            )
        )
        return result


class Half(Trace):
    slack = 0.5


def model(n=39):
    path = RUN / f"round-{n:02d}.pt"
    assert digest(path) == read(RUN / "verified.json")["checkpoints"][path.name]
    state = load_checkpoint(path)
    assert state["epoch"] == n and state["info"]["manifest_sha256"] == digest(ROOT / "source.json")
    m = StreamingModel(len(state["vocab"]), "e5-base")
    m.load_state_dict(state["model"])
    return m.eval(), state["vocab"]


def inputs():
    rows = {r["clip_id"]: r for r in read(ROOT / "source.json")["rows"] if r["split"] == "validation"}
    panel = read(ROOT / "panel-ids.json")
    assert len(rows) == 120 and len(panel) == 15
    return rows, panel


def codec(n):
    return MimiCodec(Path("artifacts/mimi/receipt.json"), codebooks=n)


def db(y):
    return float(20 * np.log10(max(1e-10, np.max(abs(y)))))


def wav(path, y):
    assert np.isfinite(y).all()
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, y, 24000, subtype="PCM_16")
    tmp.replace(path)


def score_item(folder, items):
    write(folder / "to-score.json", items)


def loudness(books=8):
    rows, keys = inputs()
    selected = keys + random.Random(SEED).sample(sorted(set(rows) - set(keys)), 5)
    c = codec(books)
    folder = DEST / ("loudness" if books == 8 else "loudness4")
    folder.mkdir(exist_ok=True)
    items = []
    stats = []
    with np.load(ROOT / "staged8.npz") as data:
        for key in selected:
            path = OUT / "validation" / (key + ".flac")
            a, sr = sf.read(path, dtype="float32")
            assert sr == 24000 and len(a) == rows[key]["samples"] and a.ndim == 1
            for gain in [0, 14]:
                x = a * np.float32(10 ** (gain / 20))
                xpad = np.pad(x, (0, (-len(x)) % 1920))
                # Floating point input retains headroom above unity without integer clipping.
                codes = c.model.encode(torch.from_numpy(xpad)[None, None].contiguous())
                y = c.model.decode(codes)[0, 0].cpu().numpy()
                same = float((codes[0].T.numpy() == data[key][:, :books]).mean())
                assert len(y) == len(xpad)
                name = f"{key}-{gain}dB.wav"
                # Reduce decoded peaks only where necessary to store valid PCM.
                scale = min(1.0, 0.98 / np.max(np.abs(y)))
                wav(folder / name, y * scale)
                stats.append(
                    dict(
                        key=key,
                        gain=gain,
                        raw_peak=db(a),
                        input_peak=db(x),
                        samples_over_unity=int((abs(x) > 1).sum()),
                        decoded_peak=db(y),
                        output_trim_db=float(20 * np.log10(scale)),
                        stored_code_match=same,
                    )
                )
                items.append(dict(file=name, clip_id=key, text=rows[key]["text"], group=str(gain)))
            table(folder / "levels.csv", stats)
            score_item(folder, items)
            print(f"Paired {books}-codebook round trips", len(stats) // 2, flush=True)
    write(folder / "done.json", dict(count=len(items)))


def output_control():
    """Same linear gain and peak safety as the codec trial, applied only after decoding."""
    src = DEST / "loudness"
    assert read(src / "done.json")["count"] == 40
    folder = DEST / "control"
    folder.mkdir(exist_ok=True)
    items = []
    for r in read(src / "to-score.json"):
        if r["group"] != "0":
            continue
        y, sr = sf.read(src / r["file"], dtype="float32")
        assert sr == 24000
        y *= np.float32(10 ** (14 / 20))
        name = r["clip_id"] + "-output-only.wav"
        wav(folder / name, y * min(1.0, 0.98 / np.max(np.abs(y))))
        items.append(dict(r, file=name, group="output_only"))
    assert len(items) == 20
    score_item(folder, items)
    write(folder / "done.json", dict(count=len(items)))


def panel_run():
    rows, keys = inputs()
    c = codec(4)
    folder = DEST / "stop"
    folder.mkdir(exist_ok=True)
    log = []
    items = []
    for n in (40, 39):
        m, v = model(n)
        for i, k in enumerate(keys):
            if n == 40 and not k.endswith("BOOK_03016"):
                continue
            r = rows[k]
            target = RUN / "speech" / ("40" if n == 40 else "best") / f"stream-60ms-{i:02}.wav"
            for variant, temp, policy, seed in [("strict", 0.8, Trace, SEED), ("half", 0.8, Half, SEED)] + (
                [] if n == 40 else [("half", 0.6, Half, s) for s in SEEDS]
            ):
                label = f"r{n}-{variant}-t{temp}-{seed}"
                name = label + f"-{i:02}.wav"
                m.first_temperature = temp
                m.stop_policy = policy
                _, y, rec = measure(m, c, r["runtime_ids"], 0.060, seed + i, 0, 0)
                wav(folder / name, y)
                trace = m.stream_stop.log
                table(folder / (name[:-4] + "-trace.csv"), trace)
                last = trace[-1]
                log.append(
                    dict(
                        group=label,
                        clip_id=k,
                        file=name,
                        seed=seed + i,
                        frames=len(trace),
                        reference_seconds=r["samples"] / 24000,
                        seconds=len(y) / 24000,
                        capped=rec["frame_cap"],
                        center=last["center"],
                        last=last["last"],
                        gap=last["gap"],
                        forced=last["forced"],
                        first_eos=next(
                            (z["frame"] for z in trace if z["complete"] and z["eos_logit"] >= 0), None
                        ),
                        matches_saved=digest(target) == digest(folder / name),
                    )
                )
                items.append(dict(file=name, clip_id=k, text=r["text"], group=label))
            table(folder / "stops.csv", log)
            score_item(folder, items)
            print("Panel", n, i + 1, "of 15", flush=True)
    write(folder / "done.json", dict(count=len(items)))


if __name__ == "__main__":
    os.umask(0o077)
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    jobs = {"level": loudness, "level4": lambda: loudness(4), "panel": panel_run, "control": output_control}
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=jobs)
    with torch.inference_mode():
        jobs[parser.parse_args().task]()
