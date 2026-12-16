"""Keep the pilot immutable. Apply user exclusions to candidate and training views."""

import os
from pathlib import Path

from .plan import CONFIG, ROOT, encode, read, save, sha, table

POLICY = read(Path(__file__).with_name("scraped-hi-exclusions.json"))
BLOCKED = POLICY["clips"]
IDS = {r[k] for r in BLOCKED for k in ("clip_id", "canonical_id")}
DIGESTS = {r["sha256"] for r in BLOCKED}


def excluded(row):
    if any(row.get(k) in IDS for k in ("clip_id", "parent_clip_id", "original_clip_id", "legacy_clip_id")):
        return True
    if any(row.get(k) in DIGESTS for k in ("source_sha256", "audio_sha256", "original_audio_sha256")):
        return True
    if "start_s" not in row:
        return False
    start = round(1000 * row["start_s"])
    end = (
        round(1000 * row["end_s"])
        if "end_s" in row
        else start + round(1000 * row.get("duration_s", row.get("duration", 0)))
    )
    return any(
        r["source_id"] == row.get("source_id") and start < r["end_ms"] and end > r["start_ms"]
        for r in BLOCKED
    )


def build():
    os.umask(0o077)
    snapshot = read(ROOT / "job.json")
    if sha(encode(snapshot)) != read(ROOT / "plan.json")["snapshot"]:
        raise ValueError("Intake changed")
    if (
        snapshot["profile"]["batch_id"] != POLICY["batch_id"]
        or POLICY["batch_id"] != read(CONFIG)["batch_id"]
    ):
        raise ValueError("Wrong batch")
    rows = snapshot["rows"]
    held = [r for r in rows if excluded(r)]
    keep = [r for r in rows if not excluded(r)]
    if {r["clip_id"] for r in held} != {r["clip_id"] for r in BLOCKED} or len(held) != len(BLOCKED):
        raise ValueError("Unexpected membership")
    if not all(r["split"] == "train" and r["cleared"] for r in keep):
        raise ValueError("Protected row")
    dest = ROOT / POLICY["batch_id"]
    original = read(dest / "splits.proposed.json")
    splits = original["input_only"]
    if set(splits["train"]) - {x["clip_id"] for x in held} != {x["clip_id"] for x in keep}:
        raise ValueError("Original split drift")
    splits["train"] = sorted(x["clip_id"] for x in keep)
    splits["excluded"] = sorted(x["clip_id"] for x in held)
    save(dest / "splits.after-review.json", original)
    save(ROOT / "job.after-review.json", dict(snapshot, rows=keep))
    table(ROOT / "excluded-speakers.csv", BLOCKED, list(BLOCKED[0]))
    summary = dict(
        excluded=len(held),
        excluded_seconds=round(sum(r["duration"] for r in held), 3),
        candidates=len(keep),
        candidate_seconds=round(sum(r["duration"] for r in keep), 3),
        pilot_remaining=sum(r["audit"] for r in keep),
        unprocessed=sum(not r["audit"] for r in keep),
        training_ready_new=0,
    )
    save(ROOT / "candidate-summary.json", summary)
    print(summary)


if __name__ == "__main__":
    build()
