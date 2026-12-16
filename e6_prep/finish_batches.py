"""Register verified, individually encrypted shared clips without marking a release as trainable."""

import os
import re
import sys
from collections import Counter

from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .batch_transfer import select
from .catalog import NAME, legacy, refresh
from .plan import ROOT, read, save, table
from .shared_pool import POOL, SLOT


def build(plan, proof):
    if set(plan) != set(proof) or len(plan) != 5000:
        raise ValueError("Incomplete transfer")
    out = []
    for k, r in sorted(plan.items()):
        obj = proof[k]
        if (
            not obj["md5"]
            or not obj["generation"]
            or not obj["sha256"]
            or obj["size"] < 29
            or not r["label"]
            or r["speech"] < 0.5
            or not r["voice"]
            or not r["decision"]
        ):
            raise ValueError("Invalid verification record")
        out.append(
            dict(
                clip_id=k,
                location="gs://voice-emotion/" + r["name"] + ".enc",
                batch=r["batch"],
                sample_count=r["samples"],
                seconds=r["samples"] / 24000,
                source_id=r["source_id"],
                source_speaker_label=r["label"],
                style=r["style"],
                gender=r["gender"],
                speaker_id=POOL,
                training_slot=SLOT,
                shared_pool_approved=True,
                voice_receipt=r["voice"],
                pool_decision=r["decision"],
                identity_flags=r["identity"],
                audio_sha256=r["audio"],
                code_sha256=r["codes"],
                source_sha256=r["source"],
                listening_pass=r["audited"],
                training_ready=False,
                **obj,
            )
        )
    if (
        Counter(r["batch"] for r in out) != {n: 1000 for n in range(14, 19)}
        or sum(r["listening_pass"] for r in out) != 20
    ):
        raise ValueError("Batch coverage drift")
    return out


def stats(inventory):
    batches = []
    for n in sorted({r["batch"] for r in inventory}):
        group = [r for r in inventory if r["batch"] == n]
        seconds = sum(r["sample_count"] for r in group) / 24000
        batches.append(
            dict(
                folder=f"batch-{n:04d}",
                batch=n,
                clips=len(group),
                seconds=seconds,
                hours=round(seconds / 3600, 6),
                stored_bytes=sum(r["size"] for r in group),
                slots=[SLOT],
                speaker_id=POOL,
                labels=len({r["source_speaker_label"] for r in group}),
                source_count=len({r["source_id"] for r in group}),
                style_counts=dict(Counter(r["style"] for r in group)),
                gender_counts=dict(Counter(r["gender"] for r in group)),
                listening_passes=sum(r["listening_pass"] for r in group),
                training_ready=False,
                status="verified_pending_release",
            )
        )
    return batches


def finish(loc):
    base = loc / "batch14-18"
    if (base / "active.json").exists() or not read(base / "released.json")["verified"]:
        raise ValueError("Confirm worker release first")
    plan = read(base / "plan.json")
    if select(loc) != plan:
        raise ValueError("Changed inputs")
    inventory = build(plan, read(base / "verified.json"))
    batches = stats(inventory)
    save(base / "index.json", inventory)
    table(base / "recordings.csv", inventory, list(inventory[0]))
    local_credentials()
    storage = GCS()
    vault = Vault(storage, DEST, secret(KEY))
    old = vault.read(NAME)
    if old["next_batch"] != 14 or old["total"]["clips"] != 11628 or old["pending"][0]["approved_clips"] != 0:
        raise ValueError("Unexpected catalogue")
    if old.get("staged_delivery") and old["staged_delivery"]["index"]["sha256"] != sha(encode(inventory)):
        raise ValueError("Conflicting batch inventory")
    prefix = "dataset-index/scraped-hi-shared/" + loc.name + "/"

    def write(name, data):
        raw = encode(data)
        ref = vault.save(prefix + name + "-" + sha(raw), data)
        if vault.checked(ref) != raw:
            raise ValueError("Metadata verification")
        return ref

    audit = read(loc / "listening-receipt.json")
    if (
        audit["records_sha256"] != sha((loc / "human-audit.json").read_bytes())
        or not audit["human_check"]["passed"] == 20
    ):
        raise ValueError("Approval changed")
    staged = dict(
        index=write("shared-index", inventory),
        count=len(inventory),
        batches=batches,
        shared_pool=5000,
        training_slot=SLOT,
        training_ready=False,
        source=loc.name,
        seconds=sum(r["sample_count"] for r in inventory) / 24000,
        human_check=audit["human_check"],
        listening_receipt=write("listening", dict(receipt=audit, records=read(loc / "human-audit.json"))),
        flags_outside_batches=1570,
    )
    pending = dict(
        old["pending"][0],
        status="shared_batches_verified_pending_release",
        batch_folders=[r["folder"] for r in batches],
        shared_pool=5000,
        shared_seconds=staged["seconds"],
        shared_index=staged["index"],
        candidate_index=staged["index"],
        verified_recordings=5000,
        approval_scope="Shared speaker label for 5000 screened clips. 20 processed clips listened to.",
        human_check=audit["human_check"],
        training_ready=False,
    )
    report = refresh(storage, legacy(), write=True, pending=pending, staged=staged)
    if report != vault.read(NAME) or old["batches"] != report["batches"]:
        raise ValueError("Catalog verification failed")
    sheet(report, batches)
    save(
        base / "catalog.json", dict(staged=staged, verified=True, receipt=read(ROOT / "catalog-receipt.json"))
    )
    print(
        "Registered", len(inventory), "seconds", staged["seconds"], "in", len(batches), "batches", flush=True
    )


def sheet(report, batches):
    rows = [
        dict(
            folder=r["folder"],
            status="ready",
            approved_clips=r["clips"],
            approved_hours=r["hours"],
            speakers=r["speakers"],
            stored_bytes=r["stored_bytes"],
            verified=r["clips"],
        )
        for r in report["batches"]
    ]
    rows.extend(
        dict(
            folder=r["folder"],
            status=r["status"],
            approved_clips=0,
            approved_hours=0,
            stored_bytes=r["stored_bytes"],
            verified=r["clips"],
            candidate_hours=r["hours"],
            slot=SLOT,
            shared_pool=r["clips"],
            source_labels=r["labels"],
            listening_passes=r["listening_passes"],
        )
        for r in batches
    )
    table(
        ROOT / "batch-status.csv",
        rows,
        [
            "folder",
            "status",
            "verified",
            "approved_clips",
            "approved_hours",
            "speakers",
            "stored_bytes",
            "candidate_hours",
            "slot",
            "shared_pool",
            "source_labels",
            "listening_passes",
        ],
    )


if __name__ == "__main__":
    os.umask(0o077)
    if not re.fullmatch("[a-f0-9]{12}", sys.argv[1]):
        raise ValueError("Invalid run")
    finish(ROOT / "quality" / sys.argv[1])
