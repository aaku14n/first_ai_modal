"""One-shot preparation-only transfer to numbered batches. No audio on the controller."""

import base64
import json
import os
import re
import secrets
import sys
import time
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, pack
from e5_prep.approved import DEST, KEY
from e5_prep.main_stage import cloud
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .catalog import NAME
from .combined_review import combine
from .plan import ROOT, read, save


def select(loc):
    from .exclusions import excluded

    backup = read(loc / "temporary-backup.json")
    if not backup["gpu_off"] or backup["verified_clips"] != 6570:
        raise ValueError("Missing verification")
    rows, s = combine(loc)
    audit = read(loc / "human-audit.json")
    sample = [r for r in rows if r["audit"]]
    receipt = read(loc / "receipts.json")["objects"]["audit"]["sha256"]
    if (
        len(audit) != 20
        or len(sample) != 20
        or any(
            audit[r["clip_id"]]["decision"] != "pass"
            or audit[r["clip_id"]]["audit_sha256"] != receipt
            or audit[r["clip_id"]]["audio_sha256"] != r["audio_sha256"]
            for r in sample
        )
    ):
        raise ValueError("Review missing")
    good = sorted(
        [r for r in rows if r["decision"] == "candidate"],
        key=lambda r: (r["shared_pool_approved"], r["clip_id"]),
    )
    if (
        len(good) != 5000
        or sum(r["shared_pool_approved"] for r in good) != 4043
        or len({r["staged_audio_sha256"] for r in good}) != 5000
        or s["review"] != 1570
    ):
        raise ValueError("Selection changed")
    binding = sha(
        encode(
            dict(
                action="shared_slot_10_all_screened",
                ids=[r["clip_id"] for r in good],
                receipt=digest(loc / "receipts.json"),
                audit=digest(loc / "human-audit.json"),
            )
        )
    )
    selection = {}
    for i, r in enumerate(good):
        k = r["clip_id"]
        if (
            r["flags"]
            or r["speakers_detected"] != 1
            or r["overlap_s"] != 0
            or r["speech_s"] < 0.5
            or excluded(r)
            or r["staged_audio_sha256"] != r["audio_sha256"]
            or r["staged_code_sha256"] != r["code_sha256"]
        ):
            raise ValueError("Ineligible row")
        batch = 14 + i // 1000
        # This distinct suffix keeps the training reader from selecting staged material.
        name = f"GPU_POC/streaming-tts/training-ready/batch-{batch:04d}/" + sha(k.encode()) + ".pending"
        selection[k] = dict(
            label=r["speaker"],
            voice=r["voice_receipt"],
            speech=r["speech_s"],
            identity=r["identity_flags"],
            decision=binding,
            source=r["source_sha256"],
            audio=r["audio_sha256"],
            codes=r["code_sha256"],
            samples=r["staged_samples"],
            batch=batch,
            name=name,
            audited=k in audit,
            section=Path(r["staged_section"]).stem,
            style=r["style"],
            gender=r["gender"],
            source_id=r["source"],
        )
    return selection


def launch(loc, where, rows):
    b, p = cloud()
    from e4_cloud.control import GPU, IMAGE

    if b.name != "voice-emotion" or (ROOT / "quality/active.json").exists():
        raise ValueError("Wrong destination or concurrent job")
    rep = Vault(GCS(), DEST, secret(KEY)).read(NAME)
    if rep["next_batch"] != 14 or rep["total"]["clips"] != 11628 or rep["pending"][0]["candidates"] != 5000:
        raise ValueError("Catalog drift")
    old = read(loc / "finished.json")
    receipts = read(loc / "receipts.json")["objects"]
    run = secrets.token_hex(6)
    root = old["root"] + "transfer/" + run + "/"
    key = secret(where / "key")

    def sign(name, put=False, g=None, create=False):
        return b.blob(name).generate_signed_url(
            version="v4",
            method="PUT" if put else "GET",
            expiration=timedelta(hours=3),
            generation=str(g) if g else None,
            headers={"x-goog-if-generation-match": "0"} if create else None,
            content_type="application/octet-stream" if put else None,
        )

    cfg = dict(
        count=len(rows),
        status=sign(root + "status.enc", True),
        results=sign(root + "results.enc", True),
        check=sign(root + "results.enc"),
        sections={},
    )
    for k, d in rows.items():
        n = d["section"]
        if n not in cfg["sections"]:
            ref = receipts[n]
            cfg["sections"][n] = dict(
                url=sign(old["root"] + n + ".enc", g=ref["generation"]), sha=ref["sha256"], rows={}
            )
        path = d["name"] + ".enc"
        cfg["sections"][n]["rows"][k] = dict(d, put=sign(path, True, create=True), read=sign(path))
    print("Scoped upload links prepared", len(rows), flush=True)
    worker = Path("e6_prep/batch_cloud.py")
    compile(worker.read_bytes(), str(worker), "exec")
    job = where / "job.enc"
    pack(job, "input/job", key, [("batch_cloud.py", worker), ("private.json", encode(cfg))])
    blob = b.blob(root + "job.enc")
    blob.upload_from_filename(str(job), if_generation_match=0, checksum="crc32c", timeout=180)
    if sha(blob.download_as_bytes(if_generation_match=blob.generation)) != digest(job):
        raise ValueError("Package drift")
    quote = next(
        g
        for g in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
        if g["id"] == GPU and g["secure"] and g["price"]["secure"] <= 0.59
    )
    name = "tts-e6-package-" + run
    startup = Path("e4_cloud/bootstrap.py").read_text().replace("e4_cloud.worker", "batch_cloud")
    meta = dict(root=root, run=run, name=name, started=time.time(), hourly=quote["price"]["secure"])
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=30,
        entrypoint=["python", "-c", startup],
        cmd=[],
        ports=[],
        restarts=dict(policy="NEVER", terminateOnExit=False),
        gpu=dict(id=GPU, count=1, minCudaVersion="12.8", minRamPerGpu=31),
        env=dict(
            E4_BUNDLE=sign(blob.name, g=blob.generation),
            E4_SHA=digest(job),
            E4_KEY=base64.b64encode(key).decode(),
            INPUT_KEY=base64.b64encode(secret(loc / "key")).decode(),
        ),
    )
    with (where / "active.json").open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception:
        pod = p.find(name)
        if not pod:
            (where / "active.json").rename(where / (run + "-rejected.json"))
            raise RuntimeError("Allocation rejected") from None
    if pod["name"] != name:
        raise ValueError("Wrong pod")
    meta["id"] = pod["id"]
    save(where / "active.json", meta)
    print("Packaging A40", pod.get("status"), meta["hourly"], flush=True)
    watch(where, b, p, rows)


def watch(where, b, p, rows):
    meta = read(where / "active.json")
    key = AESGCM(secret(where / "key"))

    def fetch(name):
        obj = b.get_blob(meta["root"] + name + ".enc", timeout=20)
        if not obj:
            return None
        data = obj.download_as_bytes(if_generation_match=obj.generation, timeout=60)
        return key.decrypt(data[:12], data[12:], name.encode())

    last = None
    while True:
        try:
            status = fetch("status")
            if status:
                s = json.loads(status)
                if last != s:
                    print(s, flush=True)
                    save(where / "status.json", s)
                    last = s
                if s["phase"] == "failed":
                    break
                if s["phase"] == "complete":
                    body = fetch("results")
                    if not body or sha(body) != s["sha256"]:
                        raise ValueError("Receipt integrity")
                    results = json.loads(body)
                    if set(results) != set(rows):
                        raise ValueError("Coverage")
                    items = {
                        x.name: x
                        for x in b.list_blobs(prefix="GPU_POC/streaming-tts/training-ready/batch-001")
                        if x.name.endswith(".pending.enc")
                    }
                    if set(items) != {r["name"] + ".enc" for r in rows.values()}:
                        raise ValueError("Batch members")
                    for k, d in rows.items():
                        obj = items[d["name"] + ".enc"]
                        if results[k]["md5"] != obj.md5_hash or results[k]["size"] != obj.size:
                            raise ValueError("Cloud drift")
                        results[k]["generation"] = int(obj.generation)
                    save(where / "verified.json", results)
                    print("Verified cloud bundles", len(results), flush=True)
                    break
        except Exception as error:
            print(
                "Watch retry",
                type(error).__name__,
                str(error) if type(error) is ValueError else "",
                flush=True,
            )
        if time.time() - meta["started"] > 1800 or (not last and time.time() - meta["started"] > 600):
            print("Time limit", flush=True)
            break
        time.sleep(7)
    for attempt in range(40):
        try:
            pod = p.get(meta["id"])
            if not pod:
                save(where / "released.json", dict(verified=True, run=meta["run"], time=time.time()))
                (where / "active.json").rename(where / (meta["run"] + "-finished.json"))
                print("Package GPU off", flush=True)
                return
            if attempt % 6 == 0:
                p.terminate(meta["id"], meta["name"])
        except Exception as err:
            print("Release retry", type(err).__name__, flush=True)
        time.sleep(3)
    raise RuntimeError("Confirm shutdown")


if __name__ == "__main__":
    os.umask(0o077)
    tag = sys.argv[1]
    if not re.fullmatch("[0-9a-f]{12}", tag):
        raise ValueError("Invalid run")
    loc = ROOT / "quality" / tag
    where = loc / "batch14-18"
    where.mkdir(mode=0o700, exist_ok=True)
    if "--watch" in sys.argv:
        watch(where, *cloud(), read(where / "plan.json"))
    else:
        rows = select(loc)
        print("Checked", len(rows), len({r["section"] for r in rows.values()}), flush=True)
        if (where / "plan.json").exists() and rows != read(where / "plan.json"):
            raise ValueError("Changed plan")
        save(where / "plan.json", rows)
        if "--launch" in sys.argv:
            if (where / "verified.json").exists() or (where / "active.json").exists():
                raise ValueError("Existing job")
            if not (where / "key").exists():
                with (where / "key").open("xb") as f:
                    f.write(secrets.token_bytes(32))
            launch(loc, where, rows)
