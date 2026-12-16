"""Re-evaluate only the training split, preserving every original timing and audio frame."""

import csv
from pathlib import Path

import numpy as np
import soundfile as sf

from .e4_expand import RUN as D
from .e4_quality import table
from .syspin import read, sha, write

REV = D / "alignment-v2"
RULES = ("short_fraction", "edge_run", "long_phone", "high_loss")


def edge_count(b):
    return next((i for i, x in enumerate(b) if not x), len(b))


def classify(ds, score, median, non_silence=None):
    ds = np.asarray(ds)
    assert len(ds) and ds.min() > 0 and np.isfinite(score) and median > 0
    brief = ds <= 240
    edge = max(edge_count(brief), edge_count(brief[::-1]))
    peak = max(ds) if non_silence is None else non_silence
    return dict(
        zip(
            RULES,
            map(bool, [4 * int(brief.sum()) > len(ds), edge > 3, peak > 9600, score > 3 * median]),
            strict=True,
        )
    )


def activity(wave):
    # Same 10 ms energy and peak thresholds used by syspin.quiet. No waveform edits.
    durations = np.minimum(240, len(wave) - np.arange(0, len(wave), 240))
    windows = np.pad(wave, (0, (-len(wave)) % 240)).reshape(-1, 240)
    active = (((windows**2).sum(1) / durations) >= 1e-5) | (np.abs(windows).max(1) >= 0.02)
    return int(durations[active].sum())


def audit():
    REV.mkdir(exist_ok=True)
    ann = read(D / "sentence-ctc.json")
    old_path = REV / "original-timing-summary.json"
    if not old_path.exists():
        import shutil

        shutil.copy2(D / "timing-summary.json", old_path)
    old = read(old_path)
    assert ann["source"] == old["source"] == sha(D / "source.json")
    src = {r["clip_id"]: r for r in read(D / "source.json")["rows"] if r["split"] == "train"}
    metrics = {m["clip_id"]: m for m in old["metrics"]}
    assert set(src) == set(metrics) == {r["clip_id"] for r in ann["rows"]} and len(src) == 5014
    median = float(np.median([m["loss"] for m in metrics.values()]))
    rows = []
    spans = []
    for r in ann["rows"]:
        k = r["clip_id"]
        m = metrics[k]
        ends = np.array(r["ctc_ends_samples"])
        ds = np.diff(np.r_[0, ends])
        assert sum(ds) == src[k]["samples"] and len(ds) == m["phonemes"]
        phones = [p for w in r["phones"] for p in w]
        active = ds.copy()
        if max(ds) > 9600:
            path = Path(src[k]["audio"])
            assert sha(path) == src[k]["audio_sha256"]
            wave, sr = sf.read(path)
            assert sr == 24000 and len(wave) == ends[-1]
            for i in np.where(ds > 9600)[0]:
                a, b = ends[i] - ds[i], ends[i]
                active[i] = activity(wave[a:b])
                spans.append(
                    dict(
                        clip_id=k,
                        index=i,
                        phone=phones[i],
                        start_ms=a / 24,
                        end_ms=b / 24,
                        span_ms=ds[i] / 24,
                        active_ms=active[i] / 24,
                        quiet_ms=(ds[i] - active[i]) / 24,
                    )
                )
        flags = classify(ds, m["loss"], median)
        alt = classify(ds, m["loss"], median, max(active))
        rows.append(
            dict(
                clip_id=k,
                seconds=m["seconds"],
                phones=len(ds),
                short_10ms=int((ds <= 240).sum()),
                max_edge_run=max(edge_count(ds <= 240), edge_count(ds[::-1] <= 240)),
                longest_ms=max(ds) / 24,
                max_ms_after_quiet_check=max(active) / 24,
                ctc_loss=m["loss"],
                previous_drop=bool(m["flags"]),
                **flags,
                drop=any(flags.values()),
                recovered=bool(m["flags"]) and not any(flags.values()),
                drop_if_quiet_excluded=any(alt.values()),
            )
        )
    table(REV / "sample-decisions.csv", rows)
    table(REV / "long-spans.csv", spans)
    stats = {}
    for label, col in [
        ("original", "previous_drop"),
        ("as_labeled", "drop"),
        ("excluding_quiet_windows", "drop_if_quiet_excluded"),
    ]:
        good = [x for x in rows if not x[col]]
        stats[label] = dict(
            kept=len(good),
            hours=sum(x["seconds"] for x in good) / 3600,
            recovered=sum(x["previous_drop"] for x in good),
            new_drops=sum(not x["previous_drop"] and x[col] for x in rows),
            dropped=len(rows) - len(good),
        )
    stats.update(
        source=ann["source"],
        median=median,
        limit=3 * median,
        reason_totals={f: sum(r[f] for r in rows) for f in RULES},
        overlap=sum(sum(r[f] for f in RULES) > 1 for r in rows),
        long_after_quiet=int(sum(r["max_ms_after_quiet_check"] > 400 for r in rows)),
    )
    write(REV / "comparison.json", stats)
    print(stats, flush=True)


def recovery_maps():
    import torch
    from torch import nn
    from torch.nn import functional as F

    from .e4_ctc import features

    torch.set_num_threads(3)
    with (REV / "sample-decisions.csv").open(encoding="utf-8-sig") as f:
        recovered = {r["clip_id"] for r in csv.DictReader(f) if r["recovered"] == "True"}
    names = ["FINA_01554", "BOOK_05169", "AGRI_01581", "BOOK_06312", "AGRI_02259"]
    ids = ["IISc_SYSPINProject_hi_f_" + k for k in names]
    assert set(ids) <= recovered
    rows = {r["clip_id"]: r for r in read(D / "sentence-ctc.json")["rows"]}
    state = torch.load(D / "aligner.pt", map_location="cpu", weights_only=True)
    assert state["source"] == sha(D / "source.json")
    items, n = features([rows[k] for k in ids], state["inventory"])
    net = nn.Sequential(
        nn.Conv1d(64, 96, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(96, 128, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(128, 128, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(128, n, 1),
    )
    net.load_state_dict(state["weights"])
    net.eval()
    maps = {}
    with torch.inference_mode():
        for i, (r, x, y) in enumerate(items):
            logp = net(F.pad(x.T[None], (0, 8)))[0, :, : len(x)].T.log_softmax(-1)
            maps[f"{i}mel"] = x.numpy().T
            maps[f"{i}scores"] = logp[:, y].T.exp().numpy()
            maps[f"{i}ends"] = np.array(r["ctc_ends_samples"]) / 240
            print(names[i], len(y), len(x), np.min(np.diff(np.r_[0, maps[f"{i}ends"]])))
    np.savez_compressed(REV / "review-maps.npz", **maps)
    write(REV / "map-ids.json", ids)


def splits():
    from .e4_quality import report

    with (REV / "sample-decisions.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    previous = read(REV / "original-timing-summary.json")
    original = {m["clip_id"]: m for m in previous["metrics"]}
    for mode in ["as_labeled", "excluding_quiet_windows"]:
        out = REV / mode
        out.mkdir(exist_ok=True)
        updated = []
        for r in rows:
            m = original[r["clip_id"]]
            flags = [rule for rule in RULES if r[rule] == "True"]
            if (
                mode == "excluding_quiet_windows"
                and "long_phone" in flags
                and float(r["max_ms_after_quiet_check"]) <= 400
            ):
                flags.remove("long_phone")
            assert bool(flags) == (r["drop" if mode == "as_labeled" else "drop_if_quiet_excluded"] == "True")
            updated.append(dict(m, flags=flags))
        write(
            out / "timing-summary.json",
            dict(
                source=previous["source"],
                median=previous["median"],
                limit=3 * previous["median"],
                policy=mode,
                metrics=updated,
            ),
        )
        table(out / "timing-checks.csv", [{**m, "flags": ", ".join(m["flags"])} for m in updated])
        report(out, out / "timing-summary.json")


if __name__ == "__main__":
    audit()
    recovery_maps()
    splits()
