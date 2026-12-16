"""Verify the encrypted temporary backup and save its index without publishing a training batch."""

import os
import re
import sys
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

from e5_prep.main_stage import cloud
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .combined_review import combine, spool
from .plan import ROOT, read, save


def verify(tag):
    if not re.fullmatch("[a-f0-9]{12}", tag):
        raise ValueError("Unknown run")
    where = ROOT / "quality" / tag
    meta = read(where / "finished.json")
    off = read(where / "released.json")
    if not off["verified"] or off["stage"] not in {"review", "complete"} or not meta["pad_all"]:
        raise ValueError("No successful release receipt")
    bucket, gpu = cloud()
    if gpu.get(meta["id"]):
        raise ValueError("Worker still active")
    receipts = read(where / "receipts.json")
    prefix = meta["root"]
    if (
        bucket.name != "voice-emotion"
        or prefix != f"GPU_POC/streaming-tts/preparation/scraped-hi-quality/{tag}/"
    ):
        raise ValueError("Wrong temporary destination")
    gcs = GCS()
    dest = f"gs://{bucket.name}/{prefix}"
    objects = {i["name"]: i for i in gcs.list(dest)}
    files = receipts["objects"]
    if (
        not receipts["verified_on_worker"]
        or not {"audit", "results", *(f"padded-{i:03d}" for i in range(1, 67))} <= files.keys()
    ):
        raise ValueError("Incomplete worker receipts")
    for name, r in files.items():
        o = objects[prefix + name + ".enc"]
        if not o["md5"] or not r["sha256"] or any(o[f] != r[f] for f in ("generation", "size")):
            raise ValueError("Temporary backup has changed")
    rows, s = combine(where)
    counts = Counter(r["staged_section"] for r in rows)
    if len({r["clip_id"] for r in rows}) != 6570 or sorted(counts.values()) != [70] + [100] * 65:
        raise ValueError("Missing or duplicate recordings")
    if read(where / "status.json")["whisper"] != 0 or s["published"] or s["training_ready"]:
        raise ValueError("Unexpected worker configuration")
    for r in rows:
        if objects[r["staged_section"]]["generation"] != r["staged_generation"] or (
            r["section"] and objects[r["section"]]["generation"] != r["generation"]
        ):
            raise ValueError("Wrong recording version")
        if r["shared_pool_approved"] and (
            r["training_slot"] != 10 or r["flags"] or r["speakers_detected"] != 1 or r["overlap_s"]
        ):
            raise ValueError("Unsafe pooling")
    # Only metadata and hashes are read by this controller. The worker verified media before release.
    outbox = spool(where, rows)
    from clip_registry.e6 import facts

    recorded = [x[1] for path in sorted(outbox.glob("*.json")) for x in facts(read(path))]
    if sorted(recorded) != sorted(r["clip_id"] for r in rows):
        raise ValueError("Incomplete local event queue")
    v = Vault(gcs, dest, secret(where / "key"))
    proof = {}
    for name, payload in [
        ("index", rows),
        ("shared-pool", [r for r in rows if r["shared_pool_approved"]]),
        ("holds", [r for r in rows if r["flags"]]),
        ("summary", s),
        ("receipts", receipts),
    ]:
        raw = encode(payload)
        ref = v.save("temporary/" + name + "-" + sha(raw) + ".json", payload)
        if v.checked(ref) != raw:
            raise ValueError("Index mismatch")
        proof[name] = ref
    receipt = dict(
        location=dest,
        verified_clips=len(rows),
        verified_sections=len(counts),
        objects=proof,
        released=datetime.fromtimestamp(off["time"], ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds"),
        gpu_off=True,
        training_started=False,
        training_published=0,
        db_synced=False,
    )
    save(where / "temporary-backup.json", receipt)
    print({k: v for k, v in receipt.items() if k != "objects"})
    print({k: v for k, v in s.items() if k not in {"listening", "flags"}})


if __name__ == "__main__":
    os.umask(0o077)
    verify(sys.argv[1])
