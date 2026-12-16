"""Rebuild run-specific clip facts from saved SYSPIN manifests without including speech or text."""

import csv
import hashlib
import json
import os
import unicodedata
from pathlib import Path

ROOT = Path("artifacts")
OUT = ROOT / "clip-registry"
E3 = ROOT / "syspin-hi-f-5h"
E4 = ROOT / "syspin-hi-f-10h-e4"
D = E4 / "combined"
B = D / "batch1"
FIELDS = (
    "dataset clip_id batch run_id stage version source_sha256 audio_sha256 "
    "sentence_sha256 object_md5 duration_ms evidence"
).split()


def read(p):
    return json.loads(p.read_text())


def csvrows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def sentence(text):
    s = " ".join(
        "".join(
            " " if unicodedata.category(c).startswith("P") else c
            for c in unicodedata.normalize("NFC", text).lower()
        ).split()
    )
    return hashlib.sha256(s.encode()).hexdigest() if s else None


def source(f):
    rows = read(f / "source.json")["rows"]
    result = {r["clip_id"]: r for r in rows}
    assert len(rows) == len(result)
    return result


def facts():
    prior = source(E3)
    combined = source(D)
    final = source(B)
    split = read(B / "filtered-split.json")
    tests = read(E4 / "reserved-test/source.json")["files"]
    review = {r["clip_id"]: r["reason"] for r in csvrows(D / "review.csv")}
    hold = {r["clip_id"]: "unresolved onset" for r in csvrows(D / "start-review/held.csv")}
    assert len(hold) == 445 and not set(hold) & set(review)
    review.update(hold)
    extra = {r["clip_id"]: r for r in csvrows(E4 / "extra-2h-audit/clips.csv")}
    assert set(tests) == set(split["test"]) and set(split["train"] + split["validation"]) == final.keys()
    assert not final.keys() & (review.keys() | tests.keys())
    train3 = {k for k, v in prior.items() if v["split"] == "train"}
    train4 = set(split["train"])
    assert len(train3) == 2013 and len(train4) == 4535
    assert not (train3 | train4) & set(split["validation"] + split["test"])
    assert {k for k, r in prior.items() if r["split"] == "validation"} == set(split["validation"])
    assert read(D / "codes-verified.json")["clips"] == 5134
    assert read(B / "codes-verified.json")["clips"] == len(final)
    assert {r["clip_id"] for r in read(B / "sentence-ctc.json")["rows"]} == train4
    rounds = {}
    for run, expected in [("e3", 38), ("e4", 40)]:
        status = read(ROOT / "clean-tts/wiki-depth" / run / "status.json")
        assert len(status["rounds"]) == expected and status["rounds"][-1]["round"] == expected
        rounds[run] = dict(completed_rounds=expected, updates=status["updates"])

    def event(k, run, stage, r, version="v1", **info):
        ms = round(int(r["samples"]) / 24) if r.get("samples") else None
        return (
            "syspin-hi-f",
            k,
            "batch-2" if run == "intake-2" else "batch-1",
            run,
            stage,
            version,
            r.get("source_sha256"),
            r.get("audio_sha256"),
            sentence(r.get("text", "")),
            r.get("md5"),
            ms,
            json.dumps(info, sort_keys=True),
        )

    for k, r in sorted(prior.items()):
        if k in train3:
            yield event(k, "e3", "prepared", r)
            yield event(k, "e3", "trained", r, **rounds["e3"])
        else:
            yield event(k, "e3", r["split"], r)
    for k, r in sorted(tests.items()):
        yield event(k, "e4", "test", r)
    for k, r in sorted(combined.items()):
        if r["split"] in ["train", "validation"]:
            yield event(k, "e4", "encoded", r, "mimi8-before-start-check")
        if r["split"] == "train":
            yield event(k, "e4", "aligned", r, "ctc-before-start-check")
    for k, reason in sorted(review.items()):
        yield event(k, "e4", "review", combined.get(k, extra.get(k, {})), reason=reason)
    for k, r in sorted(final.items()):
        yield event(
            k, "e4", "encoded", r, "mimi8-final", reused=r["audio_sha256"] == combined[k]["audio_sha256"]
        )
        if k in train4:
            yield event(k, "e4", "aligned", r, "ctc-final")
            yield event(k, "e4", "prepared", r)
            yield event(k, "e4", "trained", r, **rounds["e4"])
        else:
            yield event(k, "e4", "validation", r)
    for r in read(OUT / "incoming-2.json"):
        yield event(r["clip_id"], "intake-2", "received", r, r["generation"], bytes=r["size"])


def main():
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    rows = list(facts())
    assert len({(x[0], x[1], x[3], x[4], x[5]) for x in rows}) == len(rows)
    tmp = OUT / "stages.tmp"
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    tmp.replace(OUT / "stages.csv")
    print("Stage records", len(rows), "unique IDs", len({x[1] for x in rows}))


if __name__ == "__main__":
    main()
