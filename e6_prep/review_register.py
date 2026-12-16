"""Index only verified review outputs after writes settle. Keep the released split unchanged."""

import os, sys, re, json, time
from .plan import ROOT, read, save, table
from .review_stream import Queue, FinalQueue
from .finish_batches import stats, sheet
from .catalog import NAME, refresh, legacy
from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, encode, secret, sha


def inventory(q):
    entries = read(q.loc / "batch14-18/index.json")
    for k, obj in sorted(q.done.items()):
        if "hold" in obj:
            continue
        d = q.rows[k]
        if q.final and (not obj.get("regenerated") or d["independent"]):
            raise ValueError("Unverified reprocessing")
        if (
            obj["name"] != d["name"]
            or obj["decision"] != d["decision"]
            or not obj.get("generation")
            or d["review"]["decision"] not in ("whisper", "approve")
            or d["batch"] not in (19, 20)
        ):
            raise ValueError("Invalid feedback receipt")
        entries.append(
            dict(
                clip_id=k,
                location="gs://voice-emotion/" + d["name"] + ".enc",
                batch=d["batch"],
                sample_count=d["samples"],
                seconds=d["samples"] / 24000,
                source_id=d["source_id"],
                source_speaker_label=d["label"],
                style=d["style"],
                gender=d["gender"],
                speaker_id="spk_minor",
                training_slot=10,
                shared_pool_approved=True,
                voice_receipt=d["voice"],
                pool_decision=d["decision"],
                identity_flags=d["identity"],
                audio_sha256=d["audio"],
                code_sha256=obj.get("regenerated", d["codes"]),
                source_sha256=d["source"],
                listening_pass=False,
                training_ready=False,
                review_source=d["review"]["transcript_source"],
                review_number=d["review"]["number"],
                **{x: obj[x] for x in ("generation", "size", "md5", "sha256")},
            )
        )
    assert len(set(r["clip_id"] for r in entries)) == len(entries) == 5000 + q.status()["verified"]
    assert len(set(r["audio_sha256"] for r in entries)) == len(entries)
    return entries


def disposition(q):
    records = []
    for v in q.log:
        n = v["number"]
        k = q.held[n]["clip_id"]
        d = q.rows.get(k, {})
        obj = q.done.get(k, {})
        state = (
            "rejected"
            if v["decision"] == "reject"
            else "held"
            if ("hold" in obj or k in q.skip)
            else "verified_pending_release"
            if "generation" in obj
            else "pending"
        )
        records.append(
            dict(
                number=n,
                clip_id=k,
                decision=v["decision"],
                status=state,
                batch=d["batch"] if "generation" in obj else None,
                independent_flags="|".join(d.get("independent", [])),
                result=obj.get("hold", q.skip.get(k, "")),
                seconds=q.held[n]["staged_samples"] / 24000,
                code_sha256=obj.get("regenerated"),
                approved_transcript=v["selected_text"],
                cloud_generation=obj.get("generation"),
            )
        )
    table(q.folder / "dispositions.csv", records, list(records[0]))
    return records


def register(q):
    entries = inventory(q)
    details = disposition(q)
    extra = {}
    if q.final:
        from .review_exclusions import check_saved

        ref = read(ROOT / "rejected" / q.loc.name / "verified.json")
        extra = {"review_exclusions": ref}
        check_saved(entries, extra)
        if (
            set(q.rows) != set(q.done)
            or any(not r.get("regenerated") for r in q.done.values())
            or len(q.log) != 1570
            or any(row["status"] == "pending" for row in details)
        ):
            raise ValueError("Incomplete reprocessing")
        if (q.folder / "active.json").exists() or not list(q.folder.glob("*/released.json")):
            raise ValueError("Check worker release")
        extra.update(
            rejected_review_clips=q.status()["rejected"],
            reprocessed=len(q.rows),
            reviewed_holds=sum("hold" in o for o in q.done.values()),
        )
    local_credentials()
    store = GCS()
    vault = Vault(store, DEST, secret(KEY))
    if q.final and vault.checked(ref) != encode(read(ROOT / "rejected" / q.loc.name / "rejected.json")):
        raise ValueError("Rejected list verification failed")
    old = vault.read(NAME)
    prev = old["staged_delivery"]
    members = {r["clip_id"]: r for r in entries}
    prior = json.loads(vault.checked(prev["index"]))
    archived = {}
    if q.final and (q.folder / "superseded.json").exists():
        archived = read(q.folder / "superseded.json")
        for k, v in archived.items():
            if (
                k not in q.existing
                or v["original"] != q.existing[k]
                or not v["path"].startswith(q.home + "superseded/")
            ):
                raise ValueError("Missing prior membership")
            obj = store.info("voice-emotion", v["path"])
            if (
                not obj
                or obj["generation"] != v["generation"]
                or obj["md5"] != q.existing[k]["md5"]
                or obj["size"] != q.existing[k]["size"]
            ):
                raise ValueError("Unverified superseded record")

    def matches(r):
        k = r["clip_id"]
        if members.get(k) == r:
            return True
        if k not in archived:
            return False
        saved = archived[k]["original"]
        return (
            r["location"] == "gs://voice-emotion/" + saved["name"] + ".enc"
            and r["batch"] == 19
            and r["training_ready"] is False
            and all(r[x] == saved[x] for x in ("generation", "md5", "size", "sha256"))
        )

    if (
        q.loc.name != prev["source"]
        or old["total"]["clips"] != 11628
        or len(prior) != prev["count"]
        or any(not matches(r) for r in prior)
    ):
        raise ValueError("Prior batches changed")

    def put(name, value):
        body = encode(value)
        ref = vault.save(
            "dataset-index/scraped-hi-shared/" + q.loc.name + "/" + name + "-" + sha(body), value
        )
        if vault.checked(ref) != body:
            raise ValueError("Inventory verification")
        return ref

    if archived:
        extra["superseded_index"] = put("superseded", archived)
    index = put("shared-index", entries)
    proof = put("feedback", dict(events=q.log, receipts=q.done, excluded=q.skip, **extra))
    if q.final:
        extra["review_history"] = put(
            "review-history",
            dict(original=read(q.page.path), corrections=read(q.loc / "review-corrections.json")),
        )
    batches = stats(entries)
    n = len(entries)
    seconds = sum(e["sample_count"] for e in entries) / 24000
    staged = dict(
        prev,
        index=index,
        count=n,
        batches=batches,
        seconds=seconds,
        shared_pool=n,
        flags_outside_batches=6570 - n,
        review_index=proof,
        feedback=q.status(),
        **extra,
    )
    pending = dict(
        old["pending"][0],
        batch_folders=[r["folder"] for r in batches],
        shared_pool=n,
        shared_seconds=seconds,
        candidate_seconds=seconds,
        candidates=n,
        held=6570 - n,
        shared_index=index,
        candidate_index=index,
        verified_recordings=n,
        approval_scope="Screened shared clips plus individually reviewed recordings after additional checks.",
        review_index=proof,
        review_counts=q.status(),
        training_ready=False,
        **extra,
    )
    report = refresh(store, legacy(), write=True, pending=pending, staged=staged)
    if vault.read(NAME) != report:
        raise ValueError("Catalog verification")
    sheet(report, batches)
    table(q.folder / "recordings.csv", entries, list(entries[0]) + ["review_source", "review_number"])
    save(q.folder / "catalog.json", dict(count=n, index=index, review=proof, verified=True))
    print("Registered", n, "total in pending batches", q.status(), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    if not re.fullmatch("[a-f0-9]{12}", sys.argv[1]):
        raise ValueError()
    loc = ROOT / "quality" / sys.argv[1]
    final = "--final" in sys.argv
    while (loc / ("final-review" if final else "live-review") / "active.json").exists():
        time.sleep(4)
    register((FinalQueue if final else Queue)(loc))
