"""CPU pause and pitch measurements. No optimizer or transcript interpolation."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .e4_gaps import measurements
from .e4_model import StreamingModel as E4
from .e5_data import ROOT, digest, read
from .e5_plan import PARENT
from .train_e5 import write

QUESTIONS = [
    "क्या तुम कल सुबह आओगे",
    "क्या हम यहीं रुक सकते हैं",
    "क्या बाहर बारिश हो रही है",
    "क्या तुम्हें मेरा संदेश मिला",
    "क्या वह किताब तुम्हारी है",
    "तुम आज जल्दी लौटोगे",
    "यह रास्ता स्टेशन तक जाता है",
    "उसने चाय बना ली",
    "हम अगले हफ्ते मिलेंगे",
    "आपको यह गाना पसंद है",
]


def pauses(row, y, center, marked):
    # Associate one pause with at most one boundary. Allow one position error.
    centers = np.asarray(center)
    marks = row["marks"]
    expected = np.array(
        [m["after_phone"] + i if marked else m["after_phone"] - 0.5 for i, m in enumerate(marks)]
    )
    measured = np.zeros(len(marks))
    false = 0
    trailing = 0
    gaps = measurements(y)[0]
    for a, b in gaps:
        ms = (b - a) / 24
        if b == len(y):
            trailing = ms
            continue
        if a == 0:
            continue
        mid = centers[min((a + b) // 3840, len(centers) - 1)]
        distance = np.abs(expected - mid)
        if len(distance) and distance.min() <= 1:
            j = int(distance.argmin())
            measured[j] = max(measured[j], ms)
        elif ms >= 150:
            false += 1
    commas = [i for i, m in enumerate(marks) if m["token"] == ","]
    stops = [i for i, m in enumerate(marks) if m["token"] == "।" and m["column"] != len(row["phone_ids"]) - 2]
    return dict(
        clip_id=row["clip_id"],
        commas=len(commas),
        hits=sum(int(measured[i] >= 100) for i in commas),
        ref_hits=sum(int(marks[i]["pause_ms"] >= 100) for i in commas),
        false=false,
        final_ms=trailing,
        stops_ms=[float(measured[i]) for i in stops],
        ref_stops_ms=[marks[i]["pause_ms"] for i in stops],
    )


def summary(rows):
    def mean(a):
        return float(np.mean(a)) if a else None

    count = sum(r["commas"] for r in rows)
    return dict(
        clips=len(rows),
        commas=count,
        comma_recall_pct=100 * sum(r["hits"] for r in rows) / count if count else None,
        ref_comma_pct=100 * sum(r["ref_hits"] for r in rows) / count if count else None,
        full_stop_ms=mean([x for r in rows for x in r["stops_ms"]]),
        ref_full_stop_ms=mean([x for r in rows for x in r["ref_stops_ms"]]),
        false_per_clip=mean([r["false"] for r in rows]),
        final_ms=mean([r["final_ms"] for r in rows]),
    )


@torch.inference_mode()
def baseline():
    torch.set_num_threads(3)
    d = Path("artifacts/clean-tts/wiki-depth/e4/round39-checks")
    panel = read(ROOT / "panel-ids.json")
    rows = {r["clip_id"]: r for r in read(ROOT / "source.json")["rows"] if r["split"] == "validation"}
    from .e5_gaps import guidance
    from .e5_punct import tokenize

    vocab = read(ROOT / "inventory-e5.json")
    for r in rows.values():
        r.update(tokenize(r["text"], vocab))
        guidance(r)
    if digest(Path(PARENT["checkpoint"])) != PARENT["sha256"]:
        raise ValueError("R39 changed")
    ck = torch.load(PARENT["checkpoint"], map_location="cpu", weights_only=True)
    m = E4(80).eval()
    m.load_state_dict(ck["model"])
    report = {}
    for mode in ["original", "gate08"]:
        entries = []
        for i, k in enumerate(panel):
            name = f"{mode}-{i:02d}"
            info = read(d / (name + ".stop.json"))
            wav = d / (name + ".wav")
            if info["clip_id"] != k or digest(wav) != info["sha256"]:
                raise ValueError(name)
            row = rows[k]
            x = torch.tensor([[p for p in row["phone_ids"] if p <= 80]])
            codes = torch.from_numpy(np.load(d / (name + ".npy"))).long()[None]
            y, s = sf.read(wav, dtype="float32")
            if s != 24000 or len(y) != 1920 * codes.shape[1]:
                raise ValueError(name)
            m(x, codes)
            entries.append(pauses(row, y, m.center[0].numpy(), False))
        report[mode] = dict(summary=summary(entries), clips=entries)
        print(mode, report[mode]["summary"])
    write(ROOT / "pause-baseline.json", report)


def pitch_slope(pcm):
    # Semitones per second in the final 500 ms. Reject weak/unvoiced frames.
    y = pcm[-12000:].astype(float)
    track = []
    for i in range(0, len(y) - 959, 240):
        x = y[i : i + 960] - np.mean(y[i : i + 960])
        if np.mean(x**2) < 1e-5:
            continue
        corr = np.correlate(x, x, "full")[959:]
        choices = np.where((corr[1:-1] > corr[:-2]) & (corr[1:-1] >= corr[2:]))[0] + 1
        lags = [int(j) for j in choices if 48 <= j <= 240 and corr[j] >= 0.45 * corr[0]]
        if lags:
            track.append((i / 24000, 12 * np.log2(24000 / lags[0])))
    if len(track) < 6 or track[-1][0] - track[0][0] < 0.08:
        return None
    return float(np.polyfit(*zip(*track, strict=True), 1)[0])


if __name__ == "__main__":
    baseline()
