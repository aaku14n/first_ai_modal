"""Metadata-only inventory. Never opens a WAV or runs inference on the Mac."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

from e5_prep.storage import encode, folder, sha

BASE = Path("artifacts/scraped-hi-review")
OLD = Path("artifacts/syspin-e5/normalized-main")
GPUDATA = Path("artifacts/clip-registry/training-ready/round-01-2026-12-15/gpu20h/data.json")
ROOT = Path("artifacts/e6-prep")
CONFIG = Path(__file__).with_name("scraped-hi.json")
SOURCE = "gs://voice-emotion/GPU_POC/streaming-tts/incoming/scraped-hi"
# Keep unlinked collections out of the frozen speaker map until the source is confirmed.
RESERVED_SPEAKERS = {"spk_0002": {"collection": "RASA Hindi female", "status": "awaiting_manifest"}}


def read(p):
    return json.loads(p.read_bytes())


def save(p, d):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(encode(d))
    tmp.replace(p)


def sentence(s):
    return sha(
        " ".join(
            "".join(" " if ud.category(c)[0] == "P" else c for c in ud.normalize("NFC", s.casefold())).split()
        ).encode()
    )


def table(path, rows, keys):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(
                {
                    k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v)
                    for k, v in r.items()
                }
            )


def phones(seq, vocab, text):
    p = [ud.normalize("NFD", v) if v else " " for v in seq] + [" "]
    if (
        not seq
        or p[0] == " "
        or any(a == b == " " for a, b in zip(p, p[1:], strict=False))
        or p.count(" ") != len(text.split())
        or any(v not in vocab or not 1 <= vocab[v] <= 80 for v in p)
    ):
        raise ValueError("Unmapped phone or word")
    return p


def sampling(rows, config):
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"]].append(r["clip_id"])
    rng = random.Random(config["seed"])
    return {
        x
        for k, g in sorted(groups.items())
        for x in rng.sample(sorted(g), math.ceil(len(g) * config["random_fraction"]))
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--clearance", type=Path, help="Verified source ID to license, license_ref, and training_allowed map"
    )
    args = ap.parse_args()
    os.umask(0o077)
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    cfg = read(CONFIG)
    if cfg["batch"] != "scraped-hi" or cfg["folder"] != SOURCE:
        raise ValueError("Wrong batch profile")
    inv = read(BASE / "inventory.json")
    bucket, prefix = folder(SOURCE)
    verified = read(OLD / "codes-verified.json")
    for name in ("source.json", "staged8.npz", "inventory-e5.json", "filtered-split.json"):
        with (OLD / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != verified[name]:
                raise ValueError("Changed E5 snapshot")
    old = read(OLD / "source.json")["rows"]
    test = read(OLD.parent / "reserved-local/source.json")
    split = read(OLD / "filtered-split.json")
    if {r["clip_id"] for r in test} != set(split["test"]) or len(test) != 20:
        raise ValueError("Test split changed")
    for s in ["train", "validation"]:
        if set(split[s]) != {r["clip_id"] for r in old if r["split"] == s}:
            raise ValueError("E5 split changed")
    old_ids = {r["clip_id"] for r in old + test}
    texts = {sentence(r["text_original"]) for r in old + test}
    seen = {k: sorted({r[k] for r in old + test if k in r}) for k in ("source_sha256", "audio_sha256")}
    prior = read(GPUDATA)
    vocab = read(OLD / "inventory-e5.json")
    old_seconds = sum(r["samples"] for r in old if r["split"] == "train") / 24000
    old_speakers = {r["speaker"] for r in old}
    if old_speakers != {"syspin_hi_f_spk001"}:
        raise ValueError("Unknown prior speakers")
    del old
    rows = []
    ids = set()
    md5 = set()
    source_splits = defaultdict(set)
    for kind in ["audiobooks", "podcasts"]:
        root = BASE / kind
        labels = read(root / "transcripts.json")
        assignment = {}
        for s in ["train", "val", "test"]:
            for k in (root / "splits" / f"{s}.txt").read_text().split():
                if k in assignment:
                    raise ValueError("Split collision")
                assignment[k] = s
        if set(assignment) != set(labels):
            raise ValueError("Inconsistent labels")
        with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as f:
            for x in csv.DictReader(f, delimiter="|"):
                k = x["clip_id"]
                j = labels.pop(k)
                path = kind + "/" + x["audio_path"]
                ref = inv["objects"][path]
                if (
                    path != kind + "/clips/" + k + ".wav"
                    or "/" in k
                    or "\\" in k
                    or not ref["md5"]
                    or ".." in k
                ):
                    raise ValueError("Bad source")
                if (
                    any(j[field] != x[field] for field in ["text", "source_id", "speaker_id", "license"])
                    or assignment[k] != j["split"]
                ):
                    raise ValueError("Mismatched labels")
                s = {"val": "validation"}.get(j["split"], j["split"])
                source_splits[x["source_id"]].add(s)
                norm = sentence(x["text"])
                if k in ids or k in old_ids or norm in texts or ref["md5"] in md5:
                    raise ValueError("Duplicate across split or batch: " + k)
                ids.add(k)
                texts.add(norm)
                md5.add(ref["md5"])
                rows.append(
                    dict(
                        clip_id=k,
                        split=s,
                        kind=kind,
                        source_id=x["source_id"],
                        license=x["license"],
                        license_ref=None,
                        title=j["source"],
                        url=j["url"],
                        start_s=j["start_in_source_s"],
                        separated=x["separated"],
                        text_source="human_corrected" if j["checked_by_human"] else "asr_single",
                        speaker=x["speaker_id"],
                        style=x["style"],
                        gender=x["gender"],
                        emotion=x["emotion"],
                        intensity=x["intensity"],
                        text=x["text"],
                        phonemes=phones(j["phonemes"], vocab, x["text"]),
                        duration=float(x["duration_s"]),
                        asr=j["asr"],
                        checks=j["checks"],
                        ref=dict(bucket=bucket, name=prefix + path, **ref),
                    )
                )
        if labels:
            raise ValueError("Missing CSV rows")
    if len(ids) != len(inv["objects"]) or any(len(g) != 1 for g in source_splits.values()):
        raise ValueError("Source leak or missing files")
    from .delivery import prepare

    auth = read(args.clearance) if args.clearance else {}
    if not isinstance(auth, dict) or set(auth) - set(source_splits):
        raise ValueError("Expected evidence per source ID")
    cleared = {
        s
        for s, m in auth.items()
        if m.get("training_allowed") is True
        and m.get("cloud_processing") is True
        and m.get("license", "unknown").lower().strip() not in ("", "unknown", "pending")
        and (m.get("license_ref") or "").strip()
    }
    styles = {"read": 0, "narration": 1, "conversational": 2, "news": 3, "acted": 4, "spontaneous": 5}
    train = [x for x in rows if x["split"] == "train"]
    counts = Counter(r["speaker"] for r in train)
    for r in rows:
        r.update(
            style_id=styles[r["style"]],
            cleared=r["source_id"] in cleared,
            train_examples=counts[r["speaker"]],
        )
        if r["cleared"]:
            info = auth[r["source_id"]]
            r.update(license=info["license"], license_ref=info["license_ref"])
    job = [r for r in train if r["cleared"]]
    audit = sampling(job or train, cfg["audit"])
    for r in rows:
        r["audit"] = r["clip_id"] in audit
    fields = [
        "clip_id",
        "split",
        "kind",
        "source_id",
        "speaker",
        "train_examples",
        "style",
        "style_id",
        "emotion",
        "duration",
        "audit",
        "cleared",
    ]
    table(ROOT / "inventory.csv", rows, fields)
    table(ROOT / "sample.csv", [x for x in train if x["audit"]], fields)
    save(ROOT / "held-out.json", [r for r in rows if r["split"] != "train"])
    save(
        ROOT / "mappings.json",
        dict(
            speakers={"syspin_hi_f_spk001": "spk_0001"},
            reserved_speakers=RESERVED_SPEAKERS,
            provisional=sorted({r["speaker"] for r in rows}),
            styles=styles,
        ),
    )
    payload = dict(
        profile=cfg,
        rows=job,
        vocab=vocab,
        codec=prior["codec"],
        ctc_median=prior["ctc_median"],
        seen=seen,
        styles=styles,
        old_verified=verified["staged8.npz"],
    )
    save(ROOT / "job.json", payload)
    summary = dict(
        previous_train_seconds=old_seconds,
        previous_train_clips=len(split["train"]),
        new_splits=dict(Counter(x["split"] for x in rows)),
        new_train_seconds=round(sum(x["duration"] for x in train), 3),
        eligible_for_gpu=len(job),
        clearance_sources=len(cleared),
        provisional_speaker_labels=len({r["speaker"] for r in rows}),
        train_speaker_ids=len(counts),
        style_slots=len(styles),
        one_clip_train_ids=sum(n == 1 for n in counts.values()),
        audit_count=len(audit),
        snapshot=sha(encode(payload)),
        max_hours_before_checks=round((old_seconds + sum(x["duration"] for x in train)) / 3600, 3),
    )
    save(ROOT / "plan.json", summary)
    prepare(rows, cfg, summary, split, read(OLD / "panel-ids.json"), ROOT)
    print(summary)


if __name__ == "__main__":
    main()
