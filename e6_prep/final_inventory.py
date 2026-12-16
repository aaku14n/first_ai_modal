"""Verify final remote generations and update only the pending entry in the shared report."""

import os
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, encode, folder, secret

from .catalog import NAME, legacy, refresh
from .plan import ROOT, read, save, table


def finalize(loc):
    local_credentials()
    store = GCS()
    v = Vault(store, DEST, secret(KEY))
    bucket, _ = folder(DEST)
    meta = read(loc / "finished.json")
    summary = read(loc / "summary.json")
    proof = read(loc / "cloud-index.json")
    if not read(loc / "released.json")["verified"] or meta["mode"] != "quality" or not summary["screened"]:
        raise ValueError("Unfinished screen")
    receipts = read(loc / "receipts.json")["objects"]
    if v.read(proof["summary"]["name"]) != summary:
        raise ValueError("Summary mismatch")
    ready = v.read(proof["candidates"]["name"])
    hold = v.read(proof["held"]["name"])
    if any(
        v.checked(proof[k]) != encode(ls)
        for k, ls in [
            ("summary", summary),
            ("held", hold),
            ("candidates", ready),
            ("shared-pool", [x for x in ready if x["shared_pool_approved"]]),
        ]
    ):
        raise ValueError("Manifest version drift")
    objects = {x["name"]: x for x in store.list("gs://" + bucket + "/" + meta["root"])}
    for part, receipt in receipts.items():
        obj = objects[meta["root"] + part + ".enc"]
        if any(receipt[field] != obj[field] for field in ("size", "generation")) or not obj["md5"]:
            raise ValueError("Changed section")
    if meta.get("pad_all"):
        from collections import Counter

        stages = Counter()
        for item in ready + hold:
            f = item["staged_section"]
            if objects[f]["generation"] != item["staged_generation"] or not (
                item["staged_audio_sha256"] and item["staged_code_sha256"]
            ):
                raise ValueError("Unverified padded audio")
            stages[f] += 1
        if sorted(stages.values()) != [70] + [100] * 65:
            raise ValueError("Partial padded upload")
    approved = set(read(ROOT / "recheck" / meta["parent"] / "transcript-category.json")["clips"])
    counts = {}
    if (
        len(ready) != summary["candidates"]
        or len(hold) != summary["review"]
        or len({x["clip_id"] for x in ready + hold}) != 6570
    ):
        raise ValueError("Inventory incomplete")
    if {r["clip_id"] for r in ready + hold if r["transcript_category_approved"]} != approved or any(
        x["section"] or not x["flags"] for x in hold
    ):
        raise ValueError("Decision mismatch")
    for r in ready:
        path = r["section"]
        if not path.startswith(meta["root"]) or r["flags"] or not r["code_sha256"] or not r["audio_sha256"]:
            raise ValueError("Missing processed data")
        if path not in counts:
            ref = objects[path]
            part = path.split("/")[-1].removesuffix(".enc")
            if (
                not ref
                or ref["size"] != receipts[part]["size"]
                or ref["generation"] != receipts[part]["generation"]
            ):
                raise ValueError("Cloud version changed")
            counts[path] = [ref["generation"], 0]
        if counts[path][0] != r["generation"]:
            raise ValueError("Stale candidate")
        counts[path][1] += 1
    if len(counts) != summary["sections_with_clips"] or sum(n for g, n in counts.values()) != len(ready):
        raise ValueError("Section inventory incomplete")
    previous = v.read(NAME)
    if (
        previous["next_batch"] != 14
        or len(previous["pending"]) != 1
        or previous["pending"][0]["source_batch"] != "B20261215_scraped_hi"
        or previous["pending"][0]["approved_clips"]
    ):
        raise ValueError("Catalog changed")
    when = datetime.fromtimestamp(summary["completed_at"], ZoneInfo("Asia/Kolkata")).isoformat(
        timespec="seconds"
    )
    pending = dict(
        previous["pending"][0],
        status="pending_final_review",
        raw_sources_remaining=0,
        screened=summary["screened"],
        candidates=len(ready),
        candidate_seconds=summary["candidate_seconds"],
        held=len(hold),
        approval_scope="Provided words for prep and shared ID for one voice with uncertain identity",
        shared_pool=summary["shared_pool"],
        shared_seconds=summary["shared_seconds"],
        shared_index=proof["shared-pool"],
        held_index=proof["held"],
        padded_backups=summary["padded_backups"],
        padded_sections=summary["stage_sections"],
        transcript_approved=len(approved),
        transcript_screen_pass=summary["transcript_passed"],
        prepared_at=when,
        verified_sections=len(counts),
        candidate_index=proof["candidates"],
        summary=proof["summary"],
    )
    report = refresh(store, legacy(), write=True, pending=pending)
    if (
        report != v.read(NAME)
        or previous["batches"] != report["batches"]
        or previous["index_sha256"] != report["index_sha256"]
    ):
        raise ValueError("Catalog mismatch")
    rows = [
        dict(
            folder=b["folder"],
            status="ready",
            approved_clips=b["clips"],
            approved_hours=b["hours"],
            speakers=b["speakers"],
            stored_bytes=b["stored_bytes"],
        )
        for b in report["batches"]
    ]
    rows.append(
        dict(
            folder=pending["folder"],
            status=pending["status"],
            approved_clips=0,
            approved_hours=0,
            candidates=len(ready),
            candidate_hours=round(summary["candidate_seconds"] / 3600, 4),
            held=len(hold),
            shared_pool=summary["shared_pool"],
            padded_backups=summary["padded_backups"],
            prepared_at=when,
        )
    )
    table(
        ROOT / "batch-status.csv",
        rows,
        [
            "folder",
            "status",
            "approved_clips",
            "approved_hours",
            "speakers",
            "stored_bytes",
            "candidates",
            "candidate_hours",
            "held",
            "shared_pool",
            "padded_backups",
            "prepared_at",
        ],
    )
    save(
        loc / "verified-delivery.json",
        dict(sections=counts, pending=pending, catalog=read(ROOT / "catalog-receipt.json")),
    )
    print(
        "Verified",
        when,
        len(ready),
        len(hold),
        len(counts),
        "sections",
        summary["transcript_passed"],
        "of",
        len(approved),
        "in the transcript group",
    )


if __name__ == "__main__":
    os.umask(0o077)
    tag = sys.argv[1]
    if not re.fullmatch("[0-9a-f]{12}", tag):
        raise ValueError("Bad folder")
    finalize(ROOT / "quality" / tag)
