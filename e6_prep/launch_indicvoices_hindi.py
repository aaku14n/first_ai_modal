"""One encrypted pilot. Model weights stay on GCS until pulled by the single A40."""

import base64
import os
import re
import secrets
import time
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import requests

from e4_cloud.store import digest, pack
from e5_prep.gpu_stage import BASE as MODELS
from e5_prep.main_stage import cloud
from e5_prep.storage import encode, secret, sha

from .catalog import legacy
from .fetch_indicvoices_hindi import SPEC, filename
from .indicvoices_context import build
from .indicvoices_hindi_worker import profile
from .launch import files as original_files
from .plan import ROOT, read, save

BASE = ROOT / "indicvoices-hi"
LIMIT = 100


def files():
    names = [
        "e5_prep/approved.py",
        "e5_prep/events.py",
        "e6_prep/plan.py",
        "e6_prep/delivery.py",
        "e6_prep/scraped-hi.json",
        "e6_prep/conditioning.py",
        "e6_prep/indicvoices.json",
        "e6_prep/indicvoices_cloud.py",
        "e6_prep/indicvoices_hindi_worker.py",
        "e6_prep/fetch_indicvoices_hindi.py",
        "e6_prep/prepare_indicvoices_hindi.py",
    ]
    return sorted(set(original_files()) | set(map(Path, names)))


def scoped(split):
    from huggingface_hub import get_token, hf_hub_url

    token = get_token()
    if not token:
        raise ValueError("Missing read access")
    u = hf_hub_url(SPEC["repo"], filename(split, 0), repo_type="dataset", revision=SPEC["revision"])
    with requests.get(
        u, headers={"Authorization": "Bearer " + token}, allow_redirects=False, stream=True, timeout=25
    ) as r:
        dst = r.headers.get("location", "")
        link = urlsplit(dst)
        checksum = r.headers.get("x-linked-etag", "").strip('"')
        if (
            r.status_code != 302
            or link.scheme != "https"
            or not (link.hostname or "").endswith(".hf.co")
            or r.headers.get("x-repo-commit") != SPEC["revision"]
            or not re.fullmatch("[0-9a-f]{64}", checksum)
        ):
            raise ValueError("Source signing failed")
        return dict(url=dst, sha=checksum)


def snapshot():
    data = build(legacy(), [], read(ROOT / "pilot-after-review.json")["pilot_median"], staging_only=True)
    data["profile"] = profile()
    return data


def launch(b, p):
    from e4_cloud.control import GPU, IMAGE

    BASE.mkdir(mode=0o700, exist_ok=True)
    if (BASE / "active.json").exists():
        raise ValueError("Reconcile previous worker first")
    data = snapshot()
    for f in files():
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
    if not b.blob(asset["name"], generation=asset["generation"]).exists():
        raise ValueError("Missing encrypted assets")
    tag = secrets.token_hex(6)
    loc = BASE / tag
    loc.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    (loc / "key").write_bytes(key)
    root = "GPU_POC/streaming-tts/preparation/indicvoices-hi/" + tag + "/"

    def url(name, gen=None, put=False):
        return b.blob(name).generate_signed_url(
            version="v4",
            method="PUT" if put else "GET",
            expiration=timedelta(hours=12),
            generation=str(gen) if gen else None,
            content_type="application/octet-stream" if put else None,
        )

    names = ["progress", "diagnostic", "results", "part-001"]
    cfg = dict(
        limit=LIMIT,
        train=scoped("train"),
        valid=scoped("valid"),
        models=url(asset["name"], asset["generation"]),
        digest=asset["sha"],
        hashes={str(f): digest(f) for f in files()},
        puts={k: url(root + k + ".enc", put=True) for k in names},
        reads={k: url(root + k + ".enc") for k in names},
    )
    job = loc / "job.enc"
    pack(
        job,
        "input/job",
        key,
        [(f, f) for f in files()] + [("data.json", encode(data)), ("private.json", encode(cfg))],
    )
    blob = b.blob(root + "job.enc")
    blob.upload_from_filename(str(job), if_generation_match=0, checksum="crc32c", timeout=150)
    if sha(blob.download_as_bytes(if_generation_match=blob.generation)) != digest(job):
        raise ValueError("Readback failed")
    print("Verified package", len(cfg["hashes"]), LIMIT, flush=True)
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e6_prep.indicvoices_cloud")
        .replace("/workspace/e4", "/workspace/e6")
    )
    name = "tts-iv-hi-" + tag
    meta = dict(
        name=name,
        total=LIMIT,
        sections=1,
        mode="indicvoices-pilot",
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
            E6_MODEL_KEY=base64.b64encode(secret(MODELS / "key")).decode(),
            OMP_NUM_THREADS="3",
            HF_HUB_DISABLE_XET="1",
            HF_HUB_DISABLE_TELEMETRY="1",
            TOKENIZERS_PARALLELISM="false",
        ),
    )
    with (BASE / "active.json").open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception as exc:
        print("Capacity rejection", getattr(exc, "capacity", False), flush=True)
        pod = p.find(name)
        if not pod:
            (BASE / "active.json").rename(loc / "rejected.json")
            raise
    if pod["name"] != name:
        raise ValueError("Unexpected pod")
    meta["id"] = pod["id"]
    save(BASE / "active.json", meta)
    save(loc / "allocation.json", meta)
    print("One A40 accepted", pod.get("status"), flush=True)
    return meta


def main(resume):
    os.umask(0o077)
    b, p = cloud()
    meta = read(BASE / "active.json") if resume else launch(b, p)
    loc = BASE / meta["tag"]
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
                    (BASE / "active.json").rename(loc / "startup-error.json")
                    return
                time.sleep(12)
                continue
            info = json.loads(data)
            save(loc / "status.json", info)
            save(BASE / "status.json", info)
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
                for name, h in info["backups"].items():
                    obj = b.get_blob(meta["root"] + name + ".enc")
                    if not obj or not obj.md5_hash or obj.size < 29:
                        raise ValueError("Missing verified upload")
                    results[name] = dict(generation=obj.generation, size=obj.size, sha256=h)
                    if not name.startswith("part-"):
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
                        raise ValueError("Incomplete pilot")
                    if info["encoded"] != sum(x["has_codes"] for x in report["rows"]) or (
                        info["encoded"] and "part-001" not in results
                    ):
                        raise ValueError("Candidate mismatch")
                    print("Pilot outcome", report["native_formats"], report["reasons"], flush=True)
                elif "diagnostic" not in results:
                    raise ValueError("No failure log")
                save(
                    loc / "receipts.json", dict(objects=results, stage=info["stage"], verified_on_worker=True)
                )
                p.terminate(meta["id"], meta["name"])
                for i in range(90):
                    if not p.get(meta["id"]):
                        save(
                            loc / "released.json", dict(verified=True, stage=info["stage"], time=time.time())
                        )
                        (BASE / "active.json").rename(loc / "finished.json")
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
    main(parser.parse_args().resume)
