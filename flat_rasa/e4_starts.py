"""Audit E4 starts with frozen CTC emissions. All edits live in a separate snapshot."""

import csv
from pathlib import Path
from collections import Counter
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from scratch_align_grid import path_for
from .e4_ctc import features
from .e4_expand import RUN as D
from .e4_gaps import measurements, TICK, stats, split_spans, guidance
from .e4_quality import table
from .syspin import read, write, sha

Q = D / "start-review"
G = D / "gap-review"
BOOK = "IISc_SYSPINProject_hi_f_BOOK_03039"
PAD = 1200


def choose(y, onset, first, end, earlier=False):
    if onset is None or onset <= 3600:
        return "within_limit"
    if first <= onset:
        return "early_or_equal_phone"
    if first >= end or first % TICK or first >= len(y):
        return "uncertain_bounds"
    if earlier:
        return "earlier_acoustic_label"
    loud = np.flatnonzero(np.mean(y[:first].reshape(-1, TICK) ** 2, axis=1) >= 1e-4)
    if len(loud) and loud[-1] - loud[0] + 1 >= 10:
        return "burst_too_long"
    if len(loud) and loud[0] * TICK < first - PAD and (loud[-1] + 1) * TICK > first - PAD:
        return "cut_in_burst"
    return "candidate"


def shifted(ends, gaps, first):
    cut = first - PAD
    assert 0 < cut < first < ends[0]
    moved = [x - cut for x in ends]
    shifted_gaps = [[0, PAD]] + [[max(first, a) - cut, b - cut] for a, b in gaps if b > first]
    if len(shifted_gaps) > 1 and shifted_gaps[1][0] == PAD:
        # A blank estimated by energy must not conceal the first acoustic label.
        raise ValueError("pause overlaps first phone")
    before = split_spans(ends, gaps)
    after = split_spans(moved, shifted_gaps)
    assert all(after) and after[0][0][0] == PAD
    assert before[1:] == [[(a + cut, b + cut) for a, b in p] for p in after[1:]]
    return moved, shifted_gaps


def net_for(state):
    n = len(state["inventory"]) + 1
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
    return net.eval()


@torch.inference_mode()
def audit():
    torch.set_num_threads(3)
    Q.mkdir(exist_ok=True)
    state = torch.load(D / "aligner.pt", map_location="cpu", weights_only=True)
    assert state["source"] == sha(D / "source.json")
    model = net_for(state)
    data = read(D / "source.json")
    lookup = {r["clip_id"]: r for r in data["rows"]}
    ann = {r["clip_id"]: r for r in read(D / "sentence-ctc.json")["rows"]}
    gaps = read(G / "gaps.json")["gaps"]
    split = read(D / "filtered-split.json")
    train = set(split["train"])
    rows = []
    with (G / "onsets.csv").open(encoding="utf-8-sig") as f:
        ids = [r["clip_id"] for r in csv.DictReader(f) if float(r["sustained_onset_ms"]) > 150]
    assert ids[0] == BOOK and not set(ids).intersection(split["test"])
    for start in range(0, len(ids), 32):
        group = []
        for k in ids[start : start + 32]:
            if k in ann:
                r = ann[k]
            else:
                r = dict(lookup[k])
                words = []
                word = []
                for p in r["phonemes"]:
                    if p == " ":
                        if word:
                            words.append(word)
                        word = []
                    else:
                        word.append(p)
                assert not word
                r["phones"] = words
            group.append(r)
        items, _ = features(group, state["inventory"])
        for r, x, ids_tensor in items:
            k = r["clip_id"]
            y, sr = sf.read(r["audio"])
            assert sr == 24000 and len(y) == lookup[k]["samples"]
            _, _, onset = measurements(y)
            logp = model(F.pad(x.T[None], (0, 8)))[0, :, : len(x)].T.log_softmax(-1).numpy()
            spans = path_for(logp, ids_tensor.numpy(), raw=True)
            first = spans[0][0] * TICK
            earlier = bool((logp[: first // TICK].argmax(-1) != 0).any())
            end = r["ctc_ends_samples"][0] if k in ann else len(y)
            reason = choose(y, onset, first, end, earlier)
            if reason == "candidate" and any(a <= first < b for a, b in gaps.get(k, [])):
                reason = "label_inside_quiet"
            if reason == "candidate" and first - onset > PAD:
                reason = "onset_before_cut"
            if reason == "candidate" and k not in train:
                reason = "held_out" if k not in ann else "excluded"
            raw = np.mean(y[:first].reshape(-1, TICK) ** 2, axis=1)
            loud = np.flatnonzero(raw >= 1e-4)
            rows.append(
                dict(
                    clip_id=k,
                    split=r["split"],
                    selected_train=k in train,
                    first_phone=r["phones"][0][0],
                    onset_ms=onset / 24,
                    ctc_first_ms=first / 24,
                    ctc_end_ms=end / 24 if k in ann else None,
                    earlier_label=earlier,
                    burst_span_ms=10 * (int(loud[-1] - loud[0]) + 1) if len(loud) else 0,
                    decision=reason,
                    cut_ms=(first - PAD) / 24 if reason == "candidate" else 0,
                )
            )
        if start % 160 == 0:
            print(start, len(rows), rows[0], flush=True)
    table(Q / "checks.csv", rows)
    print(
        Counter(r["decision"] for r in rows),
        Counter(r["decision"] for r in rows if r["onset_ms"] > 1000),
        flush=True,
    )


def stage():
    torch.set_num_threads(2)
    data = read(D / "source.json")
    lookup = {r["clip_id"]: r for r in data["rows"]}
    ann = {r["clip_id"]: r for r in read(D / "sentence-ctc.json")["rows"]}
    labels = read(G / "gaps.json")
    assert labels["alignment"] == sha(D / "sentence-ctc.json") and labels["source"] == sha(D / "source.json")
    split = read(D / "filtered-split.json")
    train = set(split["train"])
    with (Q / "checks.csv").open(encoding="utf-8-sig") as f:
        decisions = {r["clip_id"]: r for r in csv.DictReader(f)}
    (Q / "audio").mkdir(exist_ok=True)
    (Q / "listen").mkdir(exist_ok=True)
    changes = {}
    report = []
    timings = []
    with (G / "onsets.csv").open(encoding="utf-8-sig") as f:
        before = {r["clip_id"]: r for r in csv.DictReader(f)}
    for k, old in before.items():
        r = lookup[k]
        src = Path(r["audio"])
        new = src
        cut = 0
        assert sha(src) == r["audio_sha256"]
        dec = decisions.get(k, {})
        if dec.get("decision") == "candidate":
            assert k in train and k not in split["validation"] and k not in split["test"]
            first = int(float(dec["ctc_first_ms"]) * 24)
            cut = first - PAD
            a = ann[k]
            ends, gaps = shifted(a["ctc_ends_samples"], labels["gaps"][k], first)
            pcm, sr = sf.read(src, dtype="int16")
            assert sr == 24000 and len(pcm) == r["samples"] and sf.info(src).subtype == "PCM_16"
            new = Q / "audio" / src.name
            sf.write(new, pcm[cut:], sr, subtype="PCM_16")
            assert np.array_equal(sf.read(new, dtype="int16")[0], pcm[cut:])
            grid = guidance(a["phones"], ends, gaps)
            assert ends[-1] == len(pcm) - cut and grid.shape == (
                (ends[-1] + 1919) // 1920,
                len(r["phonemes"]),
            )
            assert (grid.sum(0) > 0).tolist() == [p != " " for p in r["phonemes"]]
            changes[k] = dict(
                audio=str(new),
                audio_sha256=sha(new),
                prior_audio_sha256=sha(src),
                cut_samples=cut,
                samples=ends[-1],
                ctc_ends_samples=ends,
                gaps=gaps,
            )
            for i, (phone, parts) in enumerate(
                zip([p for p in r["phonemes"] if p != " "], split_spans(ends, gaps), strict=True)
            ):
                for lo, hi in parts:
                    timings.append(
                        dict(
                            clip_id=k,
                            index=i,
                            phone=phone,
                            original_start_ms=(lo + cut) / 24,
                            original_end_ms=(hi + cut) / 24,
                            start_ms=lo / 24,
                            end_ms=hi / 24,
                        )
                    )
        y, sr = sf.read(new)
        assert len(y) == r["samples"] - cut and sr == 24000
        _, lead, onset = measurements(y)
        _, trailing, end = measurements(y[::-1])
        assert onset is not None
        if not cut:
            assert float(old["sustained_onset_ms"]) == onset / 24
        report.append(
            dict(
                clip_id=k,
                split=r["split"],
                selected_train=k in train,
                trim_ms=cut / 24,
                before_ms=float(old["sustained_onset_ms"]),
                initial_quiet_ms=lead / 24,
                sustained_onset_ms=onset / 24,
                trailing_quiet_ms=trailing / 24,
                tail_after_sustained_ms=None if end is None else end / 24,
                late=onset > 3600,
            )
        )

    def summary(sub):
        times = [r["tail_after_sustained_ms"] for r in sub if r["tail_after_sustained_ms"] is not None]
        return dict(
            clips=len(sub),
            prior=sum(r["before_ms"] > 150 for r in sub),
            trimmed=sum(r["trim_ms"] > 0 for r in sub),
            late_pct=100 * sum(r["late"] for r in sub) / len(sub),
            **stats(sub),
            tail_median=float(np.median(times)),
            tail_p90=float(np.percentile(times, 90)),
            tail_over150=sum(t > 150 for t in times),
        )

    out = dict(
        all=summary(report),
        train=summary([r for r in report if r["selected_train"]]),
        validation=summary([r for r in report if r["split"] == "validation"]),
        seconds_removed=sum(v["cut_samples"] for v in changes.values()) / 24000,
        training_seconds=sum(lookup[k]["samples"] - changes.get(k, {}).get("cut_samples", 0) for k in train)
        / 24000,
        decisions=dict(Counter(r["decision"] for r in decisions.values() if r["clip_id"] in train)),
    )
    write(
        Q / "changes.json",
        dict(
            source=labels["source"],
            alignment=labels["alignment"],
            gap_sha=sha(G / "gaps.json"),
            changes=changes,
        ),
    )
    table(Q / "phone-spans.csv", timings)
    table(Q / "after.csv", report)
    write(Q / "summary.json", out)
    print(out, flush=True)
    long = sorted(changes, key=lambda k: -float(decisions[k]["onset_ms"]))
    normal = [k for k in changes if float(decisions[k]["onset_ms"]) <= 1000]
    import random

    chosen = [BOOK] + long[:4] + random.Random(314159).sample(normal, 6)
    audio = []
    for i, k in enumerate(chosen):
        r = lookup[k]
        pcm, sr = sf.read(r["audio"], dtype="int16")
        cut = changes[k]["cut_samples"] if k != BOOK else int(float(decisions[k]["ctc_first_ms"]) * 24) - PAD
        for lab, y in [("before", pcm[: cut + 36000]), ("after", pcm[cut : cut + 36000])]:
            sf.write(Q / "listen" / f"{i:02}-{lab}.wav", y, sr)
        audio.append(
            dict(
                number=i,
                clip_id=k,
                words=r["text"][:55],
                cut_ms=cut / 24,
                mode="review only" if k == BOOK else "trimmed copy",
            )
        )
    table(Q / "listen.csv", audio)


def proposal():
    split = read(D / "filtered-split.json")
    panel = read(D.parent / "validation/panel-ids.json")
    gate = read(D / "gate.json")
    rows = {r["clip_id"]: r for r in read(D / "source.json")["rows"]}
    edits = read(Q / "changes.json")["changes"]
    with (Q / "after.csv").open(encoding="utf-8-sig") as f:
        report = {r["clip_id"]: r for r in csv.DictReader(f)}
    retained = [k for k in split["train"] if report[k]["late"] == "False"]
    hold = [k for k in split["train"] if report[k]["late"] == "True"]
    affected = [k for k in panel[15:] if k in hold]
    assert set(edits) <= set(retained)
    assert not (set(retained) & set(split["test"] + split["validation"]))
    assert not {p for k in split["validation"] for p in rows[k]["phonemes"]} - {
        p for k in retained for p in rows[k]["phonemes"]
    }
    dropped = sum(rows[k]["samples"] for k in hold)
    samples = sum(edits.get(k, rows[k])["samples"] for k in retained)
    assert sum(rows[k]["samples"] for k in split["train"]) == samples + dropped + sum(
        m["cut_samples"] for m in edits.values()
    )
    assert 9 * 3600 <= samples / 24000 <= 10.5 * 3600
    assert max(float(report[k]["sustained_onset_ms"]) for k in retained) <= 150
    # Propose two length-matched replacements without modifying the original fixed panel.
    alternatives = []
    for k in affected:
        alternatives.append(
            min(
                (a for a in retained if a not in alternatives + panel and a not in edits),
                key=lambda a: (
                    rows[k]["domain"] != rows[a]["domain"],
                    abs(rows[k]["samples"] - rows[a]["samples"]),
                    a,
                ),
            )
        )
    replacement = dict(zip(affected, alternatives, strict=True))
    proposed = [replacement.get(k, k) for k in panel]
    assert proposed[:15] == panel[:15] and set(proposed[15:]) <= set(retained)
    review = gate["review"] + len(hold)
    result = dict(
        status="proposal_only",
        training_seconds=samples / 24000,
        held_seconds=dropped / 24000,
        needs_encoding=len(edits),
        review_including_late=review / (len(retained) + review),
        replacements=replacement,
        panel=proposed,
        train=retained,
        hold=hold,
        validation=split["validation"],
        test=split["test"],
    )
    write(Q / "proposed-split.json", result)
    print(
        len(retained),
        len(hold),
        result["review_including_late"],
        result["training_seconds"],
        result["held_seconds"],
        replacement,
    )
    table(Q / "held.csv", [report[k] for k in hold])


if __name__ == "__main__":
    audit()
    stage()
    proposal()
