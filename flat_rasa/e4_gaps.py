"""Separate acoustic pauses from phoneme supervision without trimming or retiming audio."""

from pathlib import Path
from collections import Counter
import numpy as np
import soundfile as sf
import torch
from .syspin import read, write, sha
from .e4_expand import RUN as D
from .e4_quality import table
from .e4_filter import classify, REV

OUT = D / "gap-review"
TICK = 240
FRAME = 1920


def measurements(y):
    widths = np.minimum(TICK, len(y) - np.arange(0, len(y), TICK))
    windows = np.pad(y, (0, (-len(y)) % TICK)).reshape(-1, TICK)
    power = (windows**2).sum(1) / widths
    quiet = (power < 1e-5) & (np.abs(windows).max(1) < 0.02)
    onset = next(
        (
            i
            for i in np.flatnonzero(power >= 1e-4)
            if i + 3 <= len(power) and np.all(power[i : i + 3] >= 1e-4)
        ),
        None,
    )
    leading = int(np.flatnonzero(~quiet)[0]) * TICK if (~quiet).any() else len(y)
    cuts = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0])).reshape(-1, 2)
    pauses = [
        (int(l * TICK), int(min(r * TICK, len(y))))
        for l, r in cuts
        if min(r * TICK, len(y)) - l * TICK >= 2400
    ]
    return pauses, leading, None if onset is None else int(onset * TICK)


def protect(ends, gaps):
    # Quiet stop closures and weak consonants can be entirely below the energy threshold.
    # Never suppress an entire sound or change a one-tick sound. Leave full uncertain
    # spans alone and only mark the remaining sustained intervals.
    kept = []
    for a, b in gaps:
        start = a
        for s, e in zip([0] + ends[:-1], ends, strict=True):
            if e <= a:
                continue
            if s >= b:
                break
            if (a <= s and e <= b) or e - s <= TICK:
                if s - start >= 2400:
                    kept.append((start, s))
                start = max(start, e)
        if b - start >= 2400:
            kept.append((start, b))
    return kept


def split_spans(ends, gaps):
    spans = []
    j = 0
    for start, end in zip([0] + ends[:-1], ends, strict=True):
        while j < len(gaps) and gaps[j][1] <= start:
            j += 1
        cursor = start
        parts = []
        for a, b in gaps[j:]:
            if a >= end:
                break
            if cursor < a:
                parts.append((cursor, min(a, end)))
            cursor = max(cursor, b)
        if cursor < end:
            parts.append((cursor, end))
        spans.append(parts)
    assert sum(b - a for group in spans for a, b in group) + sum(b - a for a, b in gaps) == ends[-1]
    return spans


def guidance(words, ends, gaps):
    cols = [i for i, p in enumerate([p for word in words for p in [*word, " "]]) if p != " "]
    width = len(cols) + len(words)
    grid = np.zeros(((ends[-1] + FRAME - 1) // FRAME, width), np.int32)
    for col, parts in zip(cols, split_spans(ends, gaps), strict=True):
        for a, b in parts:
            for f in range(a // FRAME, (b - 1) // FRAME + 1):
                grid[f, col] += min(b, (f + 1) * FRAME) - max(a, f * FRAME)
    valid = np.minimum(FRAME, ends[-1] - np.arange(len(grid)) * FRAME)
    for a, b in gaps:
        for f in range(a // FRAME, (b - 1) // FRAME + 1):
            valid[f] -= min(b, (f + 1) * FRAME) - max(a, f * FRAME)
    assert np.array_equal(grid.sum(1), valid) and np.all(grid >= 0)
    return torch.from_numpy(grid.astype("float32") / FRAME)


def stats(rows):
    out = {}
    for name in ["initial_quiet_ms", "sustained_onset_ms"]:
        vals = [v[name] for v in rows if v[name] is not None]
        out[name] = dict(
            count=len(vals),
            median=float(np.median(vals)),
            p90=float(np.percentile(vals, 90)),
            over_150=sum(v > 150 for v in vals),
            unknown=len(rows) - len(vals),
        )
    return out


def audit():
    OUT.mkdir(exist_ok=True)
    source = read(D / "source.json")
    ann = read(D / "sentence-ctc.json")
    base = read(REV / "original-timing-summary.json")
    assert ann["source"] == base["source"] == sha(D / "source.json")
    old = {m["clip_id"]: m for m in base["metrics"]}
    align = {r["clip_id"]: r for r in ann["rows"]}
    samples = []
    labels = {}
    decisions = []
    updated = []
    median = base["median"]
    for row in sorted(
        (r for r in source["rows"] if r["split"] in ("train", "validation")),
        key=lambda r: not r["clip_id"].endswith("BOOK_03039"),
    ):
        k = row["clip_id"]
        audio = Path(row["audio"])
        assert sha(audio) == row["audio_sha256"]
        y, sr = sf.read(audio)
        assert sr == 24000 and len(y) == row["samples"]
        gaps, lead, onset = measurements(y)
        samples.append(
            dict(
                clip_id=k,
                split=row["split"],
                initial_quiet_ms=lead / 24,
                sustained_onset_ms=onset / 24 if onset is not None else None,
                gaps=len(gaps),
                gap_ms=sum(b - a for a, b in gaps) / 24,
            )
        )
        if row["split"] != "train":
            continue
        r = align[k]
        m = old[k]
        ends = r["ctc_ends_samples"]
        assert ends[-1] == len(y)
        gaps = protect(ends, gaps)
        parts = split_spans(ends, gaps)
        # A phoneme split by silence is counted only over its non-gap support.
        lengths = [sum(b - a for a, b in q) for q in parts]
        original = np.diff([0] + ends)
        assert min(lengths) > 0 and all(a == b for a, b in zip(original, lengths, strict=True) if a <= TICK)
        flags = classify(original, m["loss"], median, max(lengths))
        grid = guidance(r["phones"], ends, gaps)
        labels[k] = gaps
        bad = [reason for reason, v in flags.items() if v]
        decisions.append(
            dict(
                clip_id=k,
                was_dropped=bool(m["flags"]),
                **flags,
                excluded=bool(bad),
                recovered=bool(m["flags"] and not bad),
                longest_ms=max(lengths) / 24,
                empty_targets=lengths.count(0),
                gap_frames=int((grid.sum(1) == 0).sum()),
                seconds=m["seconds"],
            )
        )
        updated.append(dict(m, flags=bad, max_non_silence_ms=max(lengths) / 24))
    assert len(samples) == 5134 and len(labels) == 5014
    table(OUT / "onsets.csv", samples)
    table(OUT / "decisions.csv", decisions)
    write(OUT / "gaps.json", dict(source=ann["source"], alignment=sha(D / "sentence-ctc.json"), gaps=labels))
    write(
        OUT / "timing-summary.json",
        dict(
            source=ann["source"],
            policy="pause_gaps",
            gap_sha=sha(OUT / "gaps.json"),
            median=median,
            limit=3 * median,
            metrics=updated,
        ),
    )
    table(OUT / "timing-checks.csv", [{**m, "flags": ", ".join(m["flags"])} for m in updated])
    table(
        OUT / "pause-spans.csv",
        [
            dict(clip_id=k, start_sample=a, end_sample=b, start_ms=a / 24, end_ms=b / 24)
            for k, intervals in labels.items()
            for a, b in intervals
        ],
    )
    stats_by_split = {
        k: stats([s for s in samples if k == "all" or s["split"] == k])
        for k in ["all", "train", "validation"]
    }
    keep = [r for r in decisions if not r["excluded"]]
    summary = dict(
        starts=stats_by_split,
        example=samples[0],
        kept=len(keep),
        hours=sum(r["seconds"] for r in keep) / 3600,
        flags=dict(Counter(v for m in updated for v in m["flags"])),
        recovered=sum(r["recovered"] for r in decisions),
        empty=sum(r["empty_targets"] for r in keep),
        gap_frames=sum(r["gap_frames"] for r in decisions),
        affected=sum(bool(g) for g in labels.values()),
    )
    write(OUT / "summary.json", summary)
    from .e4_quality import report

    report(OUT, OUT / "timing-summary.json")
    print(summary)


def publish():
    from .e4_plan import SETTINGS
    from shutil import copyfile

    gate = read(OUT / "gate.json")
    if (
        not gate["automatic_checks_pass"]
        or gate["alignment_policy"] != "pause_gaps"
        or gate["whisper"]["scored"] != 502
    ):
        raise ValueError("Incomplete E4 preparation")
    write(D.parent / "e4-settings.plan.json", SETTINGS)
    for f in ("timing-summary.json", "timing-checks.csv", "review.csv", "filtered-split.json", "gate.json"):
        tmp = D / (f + ".pending")
        copyfile(OUT / f, tmp)
        tmp.replace(D / f)


if __name__ == "__main__":
    audit()
    publish()
