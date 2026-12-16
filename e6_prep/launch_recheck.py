"""Recheck only single-issue timing and transcript candidates on one cloud A40."""

import base64
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path

from e4_cloud.store import digest, pack
from e5_prep.gpu_stage import BASE as MODELS
from e5_prep.main_stage import cloud
from e5_prep.storage import encode, secret, sha

from .launch import candidates
from .launch import files as original_files
from .plan import ROOT, read, save

BASE = ROOT / "recheck"
PREV = ROOT / "36f7920f3f94"
LIMIT = 2528
PARTS = [f"part-{i:03d}" for i in range(1, 67)]


def files():
    return sorted(set(original_files()) | {Path("e6_prep/recheck_cloud.py")})


def snapshot():
    receipts = read(PREV / "receipts.json")
    proofs = receipts["objects"]
    if not (
        read(PREV / "released.json")["verified"]
        and receipts["verified_on_worker"]
        and digest(PREV / "results.json") == proofs["results"]["sha256"]
        and set(PARTS) <= set(proofs)
    ):
        raise ValueError("Unverified parent")
    prior = read(PREV / "results.json")
    data = candidates()
    allowed = {r["clip_id"] for r in data["rows"]}
    if len(prior) != 6570 or {r["clip_id"] for r in prior} != allowed:
        raise ValueError("Parent membership drift")
    rows = [r for r in prior if r["flags"] in (["edge_review"], ["transcript_review"])]
    if (
        len(rows) != LIMIT
        or sum(r["flags"] == ["edge_review"] for r in rows) != 1463
        or {r["section"] for r in rows} != set(range(1, 67))
        or any(
            not r["has_codes"]
            or not r["audio_sha256"]
            or not r["code_sha256"]
            or r["speakers_detected"] != 1
            or r["overlap_s"] != 0
            for r in rows
        )
    ):
        raise ValueError("Target selection changed")
    q = data["profile"]["quality"]
    if q["lead_ms"] != [30, 80] or q["trail_ms"] != [100, 250] or q["pass_cer"] != 10:
        raise ValueError("Review criteria changed")
    return dict(rows=rows, codec=data["codec"], threshold=q["pass_cer"])


def quality_input(parent):
    from .stage_rechecked import collect

    manifest, _ = collect(parent)
    receipt = read(parent / "staging-receipt.json")
    if receipt["index"]["sha256"] != sha(encode(manifest)):
        raise ValueError("Candidate inventory changed")
    from .edge_limit import POLICY

    manifest["codec"] = read(ROOT / "job.after-review.json")["codec"]
    manifest["edge_policy"] = POLICY
    return manifest


def inputs(parent, pad_all):
    if pad_all:
        from .padding import manifest

        return manifest(parent)
    return quality_input(parent) if parent else snapshot()


def restore_plan(b, old, parent, data, url):
    prior = read(old / "stopped.json")
    decision = read(old / "shared-pool-decision.json")
    receipt = read(old / "partial-backup.json")
    release = read(old / "released.json")
    if not (
        prior["pad_all"]
        and prior["parent"] == parent.name
        and prior["tag"] == old.name
        and prior["root"] == f"GPU_POC/streaming-tts/preparation/scraped-hi-quality/{old.name}/"
        and release["verified"]
        and release["stage"] == "stopped_by_user"
        and prior["source"] == sha(encode(data)) == decision["source"]
        and decision["training_ready"] is False
        and decision["slot"] == 10
    ):
        raise ValueError("Stopped job does not match current input or approval")
    blobs = {o.name: o for o in b.list_blobs(prefix=prior["root"] + "padded-")}
    restored = {}
    for j, path in enumerate(sorted(data["sections"]), 1):
        name = f"padded-{j:03d}"
        h = receipt["objects"].get(name)
        if not h and name not in receipt["extra_unverified"]:
            continue
        obj = blobs.get(prior["root"] + name + ".enc")
        if not obj or not obj.md5_hash or obj.size < 29:
            if h:
                raise ValueError("Missing verified section")
            continue
        if h and (int(h["generation"]) != int(obj.generation) or h["size"] != obj.size or not h["sha256"]):
            raise ValueError("Saved section changed")
        restored[path] = dict(name=name, url=url(obj.name, obj.generation), sha256=h["sha256"] if h else None)
    if not restored or sum(bool(item["sha256"]) for item in restored.values()) != len(receipt["objects"]):
        raise ValueError("Incomplete restore plan")
    return restored, decision


def launch(b, p, *, parent=None, pad_all=False, restore=None):
    from e4_cloud.control import GPU, IMAGE

    base = ROOT / "quality" if parent else BASE
    mode = "quality" if parent else "recheck"
    if (
        (ROOT / "active.json").exists()
        or (BASE / "active.json").exists()
        or (ROOT / "quality" / "active.json").exists()
    ):
        raise ValueError("Reconcile previous worker first")
    base.mkdir(mode=0o700, exist_ok=True)
    if (base / "active.json").exists():
        raise ValueError("Reconcile previous worker first")
    data = inputs(parent, pad_all)
    limit = len(data["rows"])
    parts = [f"part-{i // 100 + 1:03d}" for i in range(0, limit, 100)] if parent else PARTS
    package = files() + ([Path("e6_prep/quality_cloud.py"), Path("e6_prep/edge_limit.py")] if parent else [])
    if parent:
        package.append(Path("e6_prep/padding.py"))
    for f in package:
        if f.suffix == ".py":
            compile(f.read_bytes(), str(f), "exec")
    g = next(
        (
            x
            for x in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
            if x["id"] == GPU and x["secure"] and x["price"]["secure"] <= 0.59
        ),
        None,
    )
    if not g:
        raise RuntimeError("No A40 at approved rate")
    print("A40 secure quote", g["price"]["secure"], flush=True)
    asset = read(MODELS / "models.json")
    if asset and not b.blob(asset["name"], generation=asset["generation"]).exists():
        raise ValueError("Missing encrypted assets")
    tag = secrets.token_hex(6)
    loc = base / tag
    loc.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    (loc / "key").write_bytes(key)
    root = f"GPU_POC/streaming-tts/preparation/scraped-hi-{mode}/{tag}/"

    def url(name, gen=None, put=False):
        return b.blob(name).generate_signed_url(
            version="v4",
            method="PUT" if put else "GET",
            expiration=timedelta(hours=12),
            generation=str(gen) if gen else None,
            content_type="application/octet-stream" if put else None,
        )

    previous = read(PREV / "finished.json")
    proofs = read(PREV / "receipts.json")["objects"]
    names = ["progress", "diagnostic", "results"] + parts
    if pad_all:
        names += [k.replace("part-", "padded-") for k in parts] + ["audit"]
    cfg = dict(
        limit=limit,
        urls={
            x["raw_ref"]["name"]: url(x["raw_ref"]["name"], x["raw_ref"]["generation"])
            for x in data["rows"]
            if x.get("raw_ref")
        },
        previous=(
            {path: url(path, ref["generation"]) for path, ref in data["sections"].items()}
            if parent
            else {k: url(previous["root"] + k + ".enc", proofs[k]["generation"]) for k in parts}
        ),
        receipts={} if parent else {k: proofs[k] for k in parts},
        models=url(asset["name"], asset["generation"]) if asset else None,
        digest=asset["sha"] if asset else None,
        hashes={str(f): digest(f) for f in package},
        puts={k: url(root + k + ".enc", put=True) for k in names},
        reads={k: url(root + k + ".enc") for k in names},
    )
    if restore:
        old = base / restore
        cfg["restored"], decision = restore_plan(b, old, parent, data, url)
        save(loc / "shared-pool-decision.json", decision)
        print("Pinned prior sections", len(cfg["restored"]), flush=True)
    job = loc / "job.enc"
    pack(
        job,
        "input/job",
        key,
        [(f, f) for f in package] + [("data.json", encode(data)), ("private.json", encode(cfg))],
    )
    blob = b.blob(root + "job.enc")
    blob.upload_from_filename(str(job), if_generation_match=0, checksum="crc32c", timeout=150)
    if sha(blob.download_as_bytes(if_generation_match=blob.generation)) != digest(job):
        raise ValueError("Readback failed")
    print("Verified package", len(cfg["hashes"]), limit, flush=True)
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", f"e6_prep.{mode}_cloud")
        .replace("/workspace/e4", "/workspace/e6")
    )
    name = f"tts-e6-{mode}-" + tag
    meta = dict(
        name=name,
        total=limit,
        sections=len(parts),
        mode=mode,
        pad_all=pad_all,
        parent=parent.name if parent else None,
        tag=tag,
        root=root,
        hourly=g["price"]["secure"],
        source=sha(encode(data)),
        job=digest(job),
        started=time.time(),
    )
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=60,
        entrypoint=["python", "-c", startup],
        cmd=[],
        ports=[],
        restarts=dict(policy="NEVER", terminateOnExit=False),
        gpu=dict(id=GPU, count=1, minCudaVersion="12.8", minRamPerGpu=31),
        env=dict(
            E4_BUNDLE=url(blob.name, blob.generation),
            E4_SHA=digest(job),
            E4_KEY=base64.b64encode(key).decode(),
            E6_PREVIOUS_KEY=base64.b64encode(secret(PREV / "key")).decode(),
            E6_MODEL_KEY=base64.b64encode(secret(MODELS / "key")).decode(),
            **({"E6_RECHECK_KEY": base64.b64encode(secret(parent / "key")).decode()} if parent else {}),
            OMP_NUM_THREADS="3",
            HF_HUB_DISABLE_XET="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        ),
    )
    if restore:
        meta["restore"] = restore
        payload["env"]["E6_RESTORE_KEY"] = base64.b64encode(secret(old / "key")).decode()
    with (base / "active.json").open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception as exc:
        print("Capacity rejection", getattr(exc, "capacity", False), flush=True)
        pod = p.find(name)
        if not pod:
            (base / "active.json").rename(loc / "rejected.json")
            raise
    if pod["name"] != name:
        raise ValueError("Unexpected pod")
    meta["id"] = pod["id"]
    save(base / "active.json", meta)
    save(loc / "allocation.json", meta)
    print("One A40 accepted", pod.get("status"), flush=True)
    return meta


def main(resume, quality=None, pad_all=False, restore=None):
    import re

    if quality and not re.fullmatch("[a-f0-9]{12}", quality):
        raise ValueError("Invalid parent")
    parent = BASE / quality if quality else None
    base = ROOT / "quality" if parent else BASE
    os.umask(0o077)
    b, p = cloud()
    if pad_all and not parent:
        raise ValueError("Padding requires a verified recheck")
    if restore and (resume or not pad_all or not re.fullmatch("[a-f0-9]{12}", restore)):
        raise ValueError("Restore needs a stopped padding run")
    meta = (
        read(base / "active.json")
        if resume
        else launch(b, p, parent=parent, pad_all=pad_all, restore=restore)
    )
    pad_all = meta.get("pad_all", False)
    if meta.get("parent") != quality:
        raise ValueError("Different parent run")
    parts = [f"part-{i + 1:03d}" for i in range(meta["sections"])]
    loc = base / meta["tag"]
    import hashlib
    import json

    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    cipher = AESGCM(secret(loc / "key"))

    def fetch(name):
        obj = b.get_blob(meta["root"] + name + ".enc", timeout=20)
        if not obj:
            return None
        raw = obj.download_as_bytes(if_generation_match=obj.generation, timeout=30)
        if base64.b64encode(hashlib.md5(raw).digest()).decode() != obj.md5_hash:
            raise ValueError("MD5 mismatch")
        return cipher.decrypt(raw[:12], raw[12:], name.encode())

    last = None
    while True:
        try:
            data = fetch("progress")
            if not data:
                pod = p.get(meta["id"])
                print("Startup", pod.get("status") if pod else "missing", flush=True)
                if not pod or time.time() - meta["started"] > 720:
                    if pod:
                        p.terminate(meta["id"], meta["name"])
                    (base / "active.json").rename(loc / "startup-error.json")
                    return
                time.sleep(12)
                continue
            info = json.loads(data)
            save(loc / "status.json", info)
            save(base / "status.json", info)
            state = (
                info["stage"],
                info.get("done"),
                info.get("whisper"),
                info.get("encoded"),
                info.get("review"),
                len(info.get("backups", {})),
                info.get("error"),
            )
            if state != last:
                print(*state, flush=True)
                last = state
            if info.get("finished"):
                results = {}
                listing = {o.name: o for o in b.list_blobs(prefix=meta["root"])}
                for name, h in info["backups"].items():
                    obj = listing.get(meta["root"] + name + ".enc")
                    if not obj or not obj.md5_hash or obj.size < 29:
                        raise ValueError("Missing verified upload")
                    results[name] = dict(generation=obj.generation, size=obj.size, sha256=h)
                    if not name.startswith(("part-", "padded-")) and name != "audit":
                        raw = fetch(name)
                        if sha(raw) != h:
                            raise ValueError("Readback digest mismatch")
                        (loc / (name + ".json")).write_bytes(raw)
                if info["stage"] != "error":
                    report = read(loc / "results.json")
                    if (
                        report["processed"] != meta["total"]
                        or len(report["rows"]) != meta["total"]
                        or report["published"] != 0
                    ):
                        raise ValueError("Incomplete recheck")
                    if (
                        info["encoded"] != sum(not x["flags"] for x in report["rows"])
                        or not set(parts) <= set(results)
                        or {r["clip_id"] for r in report["rows"]}
                        != {r["clip_id"] for r in inputs(parent, pad_all)["rows"]}
                        or (
                            pad_all
                            and not {"audit", *(k.replace("part-", "padded-") for k in parts)} <= set(results)
                        )
                    ):
                        raise ValueError("Recheck coverage mismatch")
                    print("Rechecked", report["processed"], report["reasons"], flush=True)
                elif "diagnostic" not in results:
                    raise ValueError("No failure log")
                save(
                    loc / "receipts.json", dict(objects=results, stage=info["stage"], verified_on_worker=True)
                )
                p.terminate(meta["id"], meta["name"])
                for _i in range(90):
                    if not p.get(meta["id"]):
                        save(
                            loc / "released.json", dict(verified=True, stage=info["stage"], time=time.time())
                        )
                        (base / "active.json").rename(loc / "finished.json")
                        print("Backups checked and preparation A40 released", flush=True)
                        return
                    time.sleep(3)
                raise RuntimeError("Release pending")
        except Exception as exc:
            print("Watch", type(exc).__name__, flush=True)
        time.sleep(10)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quality", metavar="RECHECK_RUN")
    parser.add_argument("--pad-all", action="store_true")
    parser.add_argument("--restore", metavar="STOPPED_PADDING_RUN")
    args = parser.parse_args()
    main(args.resume, args.quality, args.pad_all, args.restore)
