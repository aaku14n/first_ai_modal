"""Inspect only saved labels, scores and file digests. No model execution."""

import csv
import json
import os
import statistics
import unicodedata
from collections import Counter, defaultdict

from e6_prep.plan import OLD, ROOT, read

from .plan import PARENT, PARENT_HASH, SOURCE_HASH, digest, panel, ranking, verify_parent


def inspect_parent():
    verify_parent(PARENT)
    run = PARENT.parent
    if (
        read(run / "verified.json")["checkpoints"][PARENT.name] != PARENT_HASH
        or digest(OLD / "source.json") != SOURCE_HASH
    ):
        raise ValueError("Parent or data provenance")
    src = read(OLD / "source.json")
    valid = read(OLD / "panel-ids.json")
    if read(run / "info.json")["speech_keys"][:15] != valid:
        raise ValueError("Unmatched speech panel")
    scores = []
    for name in ("20", "best", "25", "30"):
        folder = run / "speech" / name

        def table(file):
            with (folder / file).open(encoding="utf-8-sig") as f:
                return {row["clip_id"]: row for row in csv.DictReader(f) if row["mode"] == "stream-60ms"}

        lengths = table("lengths.csv")
        latency = table("latency.csv")
        details = table("details.csv")
        out = panel(
            [
                dict(
                    clip_id=k,
                    cer=float(details[k]["cer"]),
                    offset=float(r["stop_offset_s"]),
                    cap=r["capped"] == "True",
                    stalls=int(latency[k]["stalls"]),
                )
                for k, r in lengths.items()
            ],
            valid,
        )
        out.update(
            epoch=read(run / "speech-verified.json")[name]["round"],
            mean_stall_ms=statistics.mean(float(x["stall_ms"]) for x in latency.values()),
        )
        scores.append(out)
    if min(scores, key=ranking)["epoch"] != 30:
        raise ValueError("Speech comparison no longer supports round 30")
    buckets = defaultdict(list)
    for row in src["rows"]:
        if row["split"] != "train":
            continue
        ends = row["ctc_ends_samples"]
        if len(ends) != sum(1 < x <= 80 for x in row["phone_ids"]) or ends[-1] != row["samples"]:
            raise ValueError("Alignment drift")
        for mark in row["marks"]:
            if mark["token"] != "।":
                continue
            end = ends[mark["after_phone"] - 1]
            ms = sum((b - a) / 24 for a, b in row["gaps"] if a <= end <= b)
            buckets["terminal" if end == row["samples"] else "internal"].append(ms)
    summary = {
        k: dict(total=len(v), zero=sum(x == 0 for x in v), mean_ms=statistics.fmean(v))
        for k, v in buckets.items()
    }
    return dict(sha256=PARENT_HASH, speech=scores, danda_pause_targets=summary)


def audit():
    os.umask(0o077)
    run = ROOT / "36f7920f3f94"
    if digest(run / "results.json") != read(run / "receipts.json")["objects"]["results"]["sha256"]:
        raise ValueError("Intake verification failed")
    inventory = read(OLD / "inventory-e5.json")
    canon = {unicodedata.normalize("NFC", k): v for k, v in inventory.items()}
    if len(canon) != len(inventory):
        raise ValueError("Ambiguous vocabulary")
    source = {r["clip_id"]: r for r in read(ROOT / "job.after-review.json")["rows"]}
    results = read(run / "results.json")
    if len(results) != len(source) or set(source) != {r["clip_id"] for r in results}:
        raise ValueError("Incomplete membership")
    sets = defaultdict(list)
    for r in results:
        flags = set(r["flags"])
        if not flags:
            if (
                not r["has_codes"]
                or r["speakers_detected"] != 1
                or r["overlap_s"]
                or r["transcript_status"] != "pass"
            ):
                raise ValueError("Unexpected clear status")
            group = "final_checks"
        elif flags == {"edge_review"}:
            group = "boundaries_only"
        elif flags == {"transcript_review"}:
            group = "transcript_only"
        else:
            group = "other_review"
        raw = source[r["clip_id"]]
        if any(canon[unicodedata.normalize("NFC", p)] != inventory[p] for p in raw["phonemes"]):
            raise ValueError("Phone ID drift")
        sets[group].append(r)
    groups = {}
    dest = ROOT / "continuation"
    dest.mkdir(exist_ok=True, mode=0o700)
    for name, rows in sets.items():
        groups[name] = dict(
            clips=len(rows),
            source_hours=sum(x["seconds"] for x in rows) / 3600,
            origins=dict(Counter(x["kind"] for x in rows)),
            labels=len({x["speaker"] for x in rows}),
        )
        with (dest / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            keys = "clip_id kind speaker seconds lead_ms trail_ms cer flags review_proof has_codes".split()
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for row in rows:
                w.writerow(
                    dict(row, review_proof=bool(row.get("review_proof")), flags="|".join(row["flags"]))
                )
    report = dict(parent=inspect_parent(), groups=groups, mapped_clips=len(results), published=0)
    (dest / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    audit()
