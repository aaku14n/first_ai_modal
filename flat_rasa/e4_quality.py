"""Report raw CTC outcomes, preserving all boundaries and original split assignments."""

import csv
import json
import random
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .e4_expand import AUDIT, RUN
from .e4_prepare import OUT, read, sha, write
from .phone_guide import targets


def table(file, rows):
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(file)


def check_codes():
    info = read(RUN / "staged8.json")
    assert info["sha"] == sha(RUN / "staged8.npz") and info["source"] == sha(RUN / "source.json")
    source = read(RUN / "source.json")
    rows = {r["clip_id"]: r for r in source["rows"] if r["split"] in ("train", "validation")}
    assert len(rows) == 5134 and set(rows).isdisjoint(source["test_ids"])
    arrays = {}
    with np.load(RUN / "staged8.npz", allow_pickle=False) as z, (RUN / "phones.jsonl").open("w") as f:
        assert set(rows) == set(z.files)
        for k, r in rows.items():
            a = z[k]
            assert a.shape == ((r["samples"] + 1919) // 1920, 8) and 0 <= a.min() <= a.max() <= 2047
            assert r["phone_ids"] == [source["vocab"][p] for p in r["phonemes"]]
            assert r["phonemes"][-1] == " " and source["vocab"][" "] == 1 and min(r["phone_ids"]) >= 1
            arrays[k] = a[:, :4].copy()
            f.write(
                json.dumps(
                    {i: r[i] for i in ("clip_id", "split", "speaker_id", "phonemes", "phone_ids")},
                    ensure_ascii=False,
                )
                + "\n"
            )
    tmp = RUN / "targets4.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(RUN / "targets4.npz")
    with np.load(RUN / "targets4.npz", allow_pickle=False) as z:
        assert set(z.files) == set(rows) and all(np.array_equal(z[k], v) for k, v in arrays.items())
    stats = dict(
        clips=len(rows),
        frames=sum(len(v) for v in arrays.values()),
        max_frames=max(map(len, arrays.values())),
        source=info["source"],
        eight=info["sha"],
        four=sha(RUN / "targets4.npz"),
        phone_file=sha(RUN / "phones.jsonl"),
    )
    write(RUN / "codes-verified.json", stats)
    print(stats, flush=True)


def boundaries(row, original):
    ends = np.array(row["ctc_ends_samples"], dtype=np.int64)
    peaks = np.array(row["ctc_peaks"])
    sizes = np.diff(np.r_[0, ends])
    samples = row["samples"]
    words = row["phones"]
    flat = [p for word in words for p in [*word, " "]]
    assert (
        flat == original["phonemes"]
        and samples == original["samples"]
        and row["audio_sha256"] == original["audio_sha256"]
    )
    assert len(sizes) == len(peaks) == sum(map(len, words)) and sizes.min() > 0 and ends[-1] == samples
    assert np.isfinite(peaks).all() and peaks.min() >= 0 and peaks.max() <= 1.00001
    cuts = np.cumsum(list(map(len, words)))[:-1]
    times = dict(samples=[v.tolist() for v in np.split(sizes, cuts)], gaps=[0] * (len(words) + 1))
    grid = targets(words, times, samples).numpy()
    assert grid.shape == ((samples + 1919) // 1920, len(flat)) and not grid[:, np.array(flat) == " "].any()
    assert np.allclose(
        grid.sum(1) * 1920, np.minimum(1920, samples - np.arange(len(grid)) * 1920), atol=0.005
    )
    assert np.allclose(grid[:, np.array(flat) != " "].sum(0) * 1920, sizes, atol=0.005)
    return sizes, peaks


def loss_limits(values):
    m = np.median(values)
    return float(m), float(3 * m)


def timing_flags(sizes, loss, limit):
    from .e4_filter import classify

    return [name for name, invalid in classify(sizes, loss, limit / 3).items() if invalid]


@torch.inference_mode()
def analyze():
    from .e4_ctc import features

    torch.set_num_threads(3)
    digest = sha(RUN / "source.json")
    data = read(RUN / "source.json")
    train = {r["clip_id"]: r for r in data["rows"] if r["split"] == "train"}
    ann = read(RUN / "sentence-ctc.json")
    state = torch.load(RUN / "aligner.pt", map_location="cpu", weights_only=True)
    assert (
        ann["fit_split"] == "train"
        and ann["source"] == digest == state["source"]
        and len(ann["history"]) == 30
    )
    assert len(ann["rows"]) == len(train) and {r["clip_id"] for r in ann["rows"]} == set(train)
    chosen = random.Random(314159).sample(sorted(train), 20)
    write(RUN / "map-ids.json", chosen)
    n = len(data["inventory"]) + 1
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
    metrics = []
    maps = {}
    with (RUN / "phone-timing.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_id",
                "token_index_0",
                "base_phone",
                "phone_id",
                "start_sample",
                "end_sample",
                "duration_samples",
                "start_ms",
                "end_ms",
                "duration_ms",
                "ctc_peak",
            ]
        )
        for offset in range(0, len(train), 200):
            items, _ = features(ann["rows"][offset : offset + 200], data["inventory"])
            for row, x, y in items:
                k = row["clip_id"]
                src = train[k]
                sizes, peaks = boundaries(row, src)
                logp = net(F.pad(x.T[None], (0, 8)))[0, :, : len(x)].T.log_softmax(-1)
                score = float(F.ctc_loss(logp[:, None], y, [len(x)], [len(y)]))
                cols = [i for i, p in enumerate(src["phonemes"]) if p != " "]
                for i, end, size, peak in zip(cols, row["ctc_ends_samples"], sizes, peaks, strict=True):
                    start = int(end - size)
                    w.writerow(
                        [
                            k,
                            i,
                            src["phonemes"][i],
                            src["phone_ids"][i],
                            start,
                            end,
                            size,
                            round(start / 24, 4),
                            round(end / 24, 4),
                            round(size / 24, 4),
                            round(peak, 7),
                        ]
                    )
                if k in chosen:
                    idx = str(chosen.index(k))
                    maps[idx + "mel"] = x.numpy().T
                    maps[idx + "scores"] = logp[:, y].T.exp().numpy()
                    maps[idx + "ends"] = np.cumsum(sizes) / 240
                metrics.append(
                    dict(
                        clip_id=k,
                        seconds=src["samples"] / 24000,
                        phonemes=len(sizes),
                        loss=score,
                        short=int(sum(sizes < 480)),
                        minimum_ms=min(sizes) / 24,
                        mean_peak=float(peaks.mean()),
                    )
                )
            print("Audited", len(metrics), flush=True)
    np.savez_compressed(RUN / "review-maps.npz", **maps)
    median, limit = loss_limits([t["loss"] for t in metrics])
    for m, row in zip(metrics, ann["rows"], strict=True):
        m["flags"] = timing_flags(np.diff([0, *row["ctc_ends_samples"]]), m["loss"], limit)
    table(RUN / "timing-checks.csv", [{**m, "flags": ", ".join(m["flags"])} for m in metrics])
    write(
        RUN / "timing-summary.json",
        dict(source=digest, policy="as_labeled", median=median, limit=limit, metrics=metrics),
    )
    print("Timing review", Counter(v for m in metrics for v in m["flags"]))


def report(destination=RUN, metrics_path=None):
    data = read(RUN / "source.json")
    verified = read(RUN / "codes-verified.json")
    qc = read(metrics_path or RUN / "timing-summary.json")
    assert qc.get("policy") in ("as_labeled", "excluding_quiet_windows","pause_gaps")
    assert verified["source"] == qc["source"] == sha(RUN / "source.json")
    asr = read(RUN / "whisper-progress.json")
    assert asr["scored"] == asr["total"] == len(read(RUN / "whisper-10pct.json")) == 502
    panel = read(OUT / "validation/panel-ids.json")
    metrics = qc["metrics"]
    timing = {m["clip_id"]: m["flags"] for m in metrics}
    rows = data["rows"]
    accepted = []
    reviews = []
    for r in rows:
        k = r["clip_id"]
        if r["split"] == "validation":
            continue
        flags = r["flags"] if r["split"] == "review" else timing[k]
        if flags:
            reviews.append(dict(clip_id=k, reason=", ".join(flags)))
        else:
            accepted.append(r)
    with (AUDIT / "clips.csv").open(encoding="utf-8-sig") as f:
        for rec in csv.DictReader(f):
            if rec["status"] == "review":
                reviews.append(dict(clip_id=rec["clip_id"], reason=rec["flags"]))
    samples = sum(r["samples"] for r in accepted)
    reserve = []
    order = sorted(
        (r for r in accepted if r["clip_id"] not in panel and r.get("extra_2h")), key=lambda r: r["clip_id"]
    )
    random.Random(314159).shuffle(order)
    while samples > 10.5 * 86400000:
        r = order.pop()
        samples -= r["samples"]
        reserve.append(r["clip_id"])
    ids = [r["clip_id"] for r in accepted if r["clip_id"] not in reserve]
    val = [r for r in rows if r["split"] == "validation"]
    keep = set(ids)
    phones = {p for r in accepted if r["clip_id"] in keep for p in r["phonemes"]}
    missing = sorted({p for r in val for p in r["phonemes"]} - phones)
    short = sum(m["short"] > 0 for m in metrics)
    coverage = sum(not m["flags"] for m in metrics) / len(metrics)
    review_rate = len(reviews) / (len(accepted) + len(reviews))
    assert len(accepted) + len(reviews) == 5078 and len(metrics) == 5014
    checks = dict(
        hours=9 <= samples / 86400000 <= 10.5,
        review_rate=review_rate < 0.03,
        alignment_coverage=coverage >= 0.98,
        whole_clip_filter=len(metrics) == len(timing) == 5014 and qc["limit"] == 3 * qc["median"],
        validation_phones=not missing,
        encoded=verified["clips"] == 5134,
        evaluation_ids=len(val) == 120
        and len(data["test_ids"]) == 20
        and set(panel[:15]) <= {r["clip_id"] for r in val},
        training_panel=set(panel[15:]) <= keep,
        within_15s=all(r["samples"] <= 360000 and r["source_samples"] <= 720000 for r in accepted),
    )
    data_summary = dict(
        alignment_policy=qc["policy"],
        training_count=len(ids),
        seconds=samples / 24000,
        training_hours=samples / 86400000,
        validation=len(val),
        reserved_test=len(data["test_ids"]),
        reserve=len(reserve),
        review=len(reviews),
        review_rate=review_rate,
        alignment_coverage=coverage,
        short_phone_clips=short,
        short_phone_count=sum(m["short"] for m in metrics),
        total_phones=sum(m["phonemes"] for m in metrics),
        flags=dict(Counter(reason for m in metrics for reason in m["flags"])),
        median_ctc_loss=qc["median"],
        high_ctc_cutoff=qc["limit"],
        whisper=asr,
        missing_validation_phones=missing,
        checks=checks,
        automatic_checks_pass=all(checks.values()),
        domain_hours={
            d: sum(r["samples"] for r in accepted if r["clip_id"] in keep and r["domain"] == d) / 86400000
            for d in sorted({r["domain"] for r in accepted})
        },
    )
    table(destination / "review.csv", reviews)
    write(
        destination / "filtered-split.json",
        dict(
            train=ids,
            validation=[r["clip_id"] for r in val],
            reserve=reserve,
            test=data["test_ids"],
            source=qc["source"],
        ),
    )
    write(destination / "gate.json", data_summary)
    print(json.dumps(data_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys

    {"codes": check_codes, "timing": analyze, "report": report}[sys.argv[1]]()
