"""Authenticated, single-object catalog for all approved training batches."""

import os, csv, json, statistics, datetime
from collections import defaultdict, Counter
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from e5_prep.approved import local_credentials, DEST, FOLDER, KEY
from e5_prep.storage import GCS, Vault, folder, encode, secret, sha
from .plan import ROOT, OLD, read, save

NAME = "training-ready/report.json"


def legacy():
    with (FOLDER / "shared-index.csv").open() as f:
        index = list(csv.DictReader(f))
    with (FOLDER / "speech-audit.csv").open() as f:
        audits = {r["clip_id"]: r for r in csv.DictReader(f)}
    src = {r["clip_id"]: r for r in read(OLD / "source.json")["rows"] if r["split"] == "train"}
    if len(index) != 11628 or len(src) != len(index) or set(src) != {r["clip_id"] for r in index}:
        raise ValueError("Prior split or ID drift")
    out = []
    for r in index:
        k = r["clip_id"]
        x = src[k]
        a = audits.get(k)
        out.append(
            dict(
                clip_id=k,
                batch=int(r["batch"]),
                location=r["location"],
                generation=int(r["generation"]),
                seconds=x["samples"] / 24000,
                speaker="spk_0001",
                style="read",
                emotion="neutral",
                gender="f",
                origin="syspin",
                sample_cer=float(a["cer"]) if a else None,
                sample_wer=float(a["wer"]) if a else None,
            )
        )
    return out


def aggregate(index, objects):
    if len(set(x["clip_id"] for x in index)) != len(index):
        raise ValueError("Duplicate clip ID")
    if len(index) != len(objects) or {x["location"] for x in index} != set(objects):
        raise ValueError("Cloud membership mismatch")
    grouped = defaultdict(list)
    for r in index:
        obj = objects[r["location"]]
        if obj["generation"] != r["generation"] or not obj["size"] or not obj["md5"]:
            raise ValueError("Cloud object changed")
        if not r["location"].startswith(DEST + "/training-ready/batch-%04d/" % r["batch"]):
            raise ValueError("Unexpected batch path")
        grouped[r["batch"]].append(r)
    if sorted(grouped) != list(range(1, len(grouped) + 1)) or any(len(g) > 1000 for g in grouped.values()):
        raise ValueError("Check batch sequence")

    def stats(g):
        times = [r["seconds"] for r in g]
        cer = [r["sample_cer"] for r in g if r.get("sample_cer") is not None]
        wer = [r["sample_wer"] for r in g if r.get("sample_wer") is not None]
        return dict(
            clips=len(g),
            seconds=round(sum(times), 5),
            hours=round(sum(times) / 3600, 6),
            duration_s=dict(
                min=round(min(times), 3), median=round(statistics.median(times), 3), max=round(max(times), 3)
            ),
            stored_bytes=sum(objects[r["location"]]["size"] for r in g),
            speakers=len(set(r["speaker"] for r in g)),
            counts={
                k: dict(Counter(r[k] for r in g)) for k in ("origin", "speaker", "style", "emotion", "gender")
            },
            quality=dict(
                checked_generations=len(g),
                over_15s=sum(t > 15 for t in times),
                under_2s=sum(t < 2 for t in times),
                speech_sample_clips=len(cer),
                mean_cer_pct=round(statistics.mean(cer), 3) if cer else None,
                mean_wer_pct=round(statistics.mean(wer), 3) if wer else None,
            ),
        )

    return dict(
        schema="training-ready-v1",
        scope="Approved training bundles only. Held-out and review files excluded. Speech metrics cover the available audit sample only. null means not measured.",
        index_sha256=sha(encode(sorted(index, key=lambda x: x["clip_id"]))),
        total=stats(index),
        batches=[dict(batch=i, folder="batch-%04d" % i, **stats(grouped[i])) for i in sorted(grouped)],
        next_batch=len(grouped) + 1,
    )


def checked_pending(files, inventory, approved):
    """Account for explicitly registered, unreleased copies. Unknown objects still fail aggregate()."""
    remaining=dict(files)
    seen={r["clip_id"] for r in approved}
    for row in inventory:
        key=row["clip_id"]
        path=DEST+"/training-ready/batch-%04d/"%row["batch"]+sha(key.encode())+".pending.enc"
        ref=remaining.pop(path,None)
        if (key in seen or row["training_ready"] is not False or row["location"]!=path
            or row["batch"]<14 or row["speaker_id"]!="spk_minor" or row["training_slot"]!=10
            or not ref or not ref.get("md5") or any(ref[k]!=row[k] for k in ("generation","size","md5"))):
            raise ValueError("Staged batch membership or content changed")
        seen.add(key)
    return remaining


def refresh(store, index, write=False, pending=None, *, key_path=KEY, staged=None):
    bucket, prefix = folder(DEST)
    prev = store.info(bucket, prefix + NAME + ".enc")
    files = {
        "gs://" + bucket + "/" + r["name"]: r
        for r in store.list(DEST + "/training-ready")
        if r["name"] != prefix + NAME + ".enc" and not r["name"].endswith("/")
    }
    old_report = json.loads(Vault(store, DEST, secret(key_path)).get(NAME, prev)) if prev else {}
    if staged is None:
        staged=old_report.get("staged_delivery")
    if staged:
        inventory=json.loads(Vault(store,DEST,secret(key_path)).checked(staged["index"]))
        if len(inventory)!=staged["count"] or not inventory:
            raise ValueError("Incomplete staged index")
        files=checked_pending(files,inventory,index)
    report = aggregate(index, files)
    if staged:
        report["staged_delivery"]=staged
    if pending is not None:
        if pending["batch"] != report["next_batch"] or pending["approved_clips"] != 0:
            raise ValueError("Invalid pending batch")
        report["pending"] = [pending]
    elif prev:
        if old_report.get("pending") and old_report["next_batch"] == report["next_batch"]:
            report["pending"] = old_report["pending"]
    report["checked_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    if write:
        aad = (prefix + NAME).encode()
        key = AESGCM(secret(key_path))
        if prev:
            raw = store.get(prev)
            old = json.loads(key.decrypt(raw[:12], raw[12:], aad))
            if (
                old["schema"] != report["schema"]
                or old["batches"] != report["batches"][: len(old["batches"])]
            ):
                raise ValueError("Do not replace earlier batch summaries")
        nonce = os.urandom(12)
        body = nonce + key.encrypt(nonce, encode(report), aad)
        blob = store.client.bucket(bucket).blob(prefix + NAME + ".enc")
        blob.upload_from_string(
            body,
            content_type="application/octet-stream",
            if_generation_match=prev["generation"] if prev else 0,
            checksum="crc32c",
        )
        check = store.info(bucket, blob.name)
        raw = store.get(check)
        if raw != body or key.decrypt(raw[:12], raw[12:], aad) != encode(report):
            raise ValueError("Report verification failed")
        save(
            ROOT / "catalog-receipt.json",
            dict(
                location=DEST + "/" + NAME + ".enc",
                generation=check["generation"],
                sha256=sha(raw),
                verified=True,
            ),
        )
    (ROOT / "training-ready-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        "Batches",
        len(report["batches"]),
        "clips",
        report["total"]["clips"],
        "hours",
        report["total"]["hours"],
        "bytes",
        report["total"]["stored_bytes"],
        "uploaded and verified",
        write,
    )
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--publish-report", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    local_credentials()
    refresh(GCS(), legacy(), args.publish_report)
