"""Stage a single scoped RunPod preparation job. Never transfer cloud account credentials."""

import base64
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

from .approved import local_credentials
from .gpu_stage import BASE, BUCKET, PREFIX
from .storage import encode, secret


def code_files():
    from e4_cloud.control import code

    return sorted(
        set(p for p, q in code())
        | {
            Path(x + ".py")
            for x in (
                "clip_registry/__init__",
                "clip_registry/export",
                "e5_prep/__init__",
                "e5_prep/gpu_worker",
                "e5_prep/storage",
                "e5_prep/catalog",
                "e5_prep/process",
                "e5_prep/pipeline",
            )
        }
    )


def test_import(files):
    with tempfile.TemporaryDirectory() as d:
        for p in files:
            dst = Path(d) / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from e5_prep import gpu_worker,process,pipeline;from flat_rasa import e4_whisper;"
                'print("Preparation modules imported, GPU speech dependencies installed separately")',
            ],
            cwd=d,
            env={**os.environ, "PYTHONPATH": ".:src"},
            check=True,
        )


def main():
    os.umask(0o077)
    local_credentials()
    from e4_cloud.control import GPU, IMAGE
    from e4_cloud.local import init
    from e4_cloud.store import digest, pack
    from e5_prep.pipeline import parts

    bucket = init()
    from emotion_clips.core.runpod import RunPod

    p = RunPod()
    receipt = BASE / "allocation.json"
    if receipt.exists():
        raise ValueError("Existing allocation. Check before retry.")
    files = code_files()
    test_import(files)
    data = json.loads((BASE / "data.json").read_bytes())
    assert len(data["rows"]) == 8291

    def url(name, method="GET", gen=None):
        return bucket.blob(name).generate_signed_url(
            version="v4",
            method=method,
            expiration=timedelta(hours=24),
            generation=gen,
            **({"content_type": "application/octet-stream"} if method == "PUT" else {}),
        )

    source = {}
    for row in data["rows"]:
        r = row["ref"]
        if r["bucket"] != BUCKET or not r["md5"]:
            raise ValueError("Invalid recording")
        source[r["name"]] = url(r["name"], gen=str(r["generation"]))
    print("Pinned read access", len(source), flush=True)
    nonce = secrets.token_hex(5)
    root = PREFIX + "jobs/" + nonce + "/"
    model = BASE / "models.json"
    while not model.exists():
        time.sleep(4)
    asset = json.loads(model.read_bytes())
    if not bucket.blob(asset["name"], generation=asset["generation"]).exists():
        raise ValueError("Missing models")
    puts = ["progress", "diagnostic"] + [
        f"section-{i:03d}" for i, _ in enumerate(parts(len(data["rows"])), 1)
    ]
    cfg = dict(
        puts={name: url(root + name + ".enc", "PUT") for name in puts},
        models=url(asset["name"], gen=str(asset["generation"])),
        digest=asset["sha"],
        urls=source,
        hashes={str(f): digest(f) for f in files},
    )
    job = BASE / "job.enc"
    pack(
        job,
        "input/job",
        secret(BASE / "key"),
        [(p, p) for p in files] + [("private.json", encode(cfg)), ("data.json", BASE / "data.json")],
    )
    remote = bucket.blob(root + "job.enc")
    remote.upload_from_filename(str(job), if_generation_match=0, checksum="crc32c", timeout=200)
    import hashlib

    if hashlib.sha256(remote.download_as_bytes()).hexdigest() != digest(job):
        raise ValueError("Package checksum mismatch")
    print("Package readback passed", flush=True)
    gpu = next(
        g
        for g in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
        if g["id"] == GPU and g["secure"] and g["price"]["secure"] <= 0.59
    )
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e5_prep.gpu_worker")
        .replace("/workspace/e4", "/workspace/syspin")
        .replace("if proc.returncode == 0:", "if proc.returncode in range(-255,256):")
    )
    name = "syspin-prep-" + nonce
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=40,
        entrypoint=["python", "-c", startup],
        cmd=[],
        ports=[],
        restarts={"policy": "NEVER", "terminateOnExit": False},
        gpu={"id": GPU, "count": 1, "minCudaVersion": "12.8", "minRamPerGpu": 31},
        env=dict(
            E4_BUNDLE=url(remote.name, gen=str(remote.generation)),
            E4_SHA=digest(job),
            E4_KEY=base64.b64encode(secret(BASE / "key")).decode(),
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_XET="1",
            OMP_NUM_THREADS="3",
        ),
    )
    meta = dict(name=name, created=time.time(), hourly=gpu["price"]["secure"], root=root)
    with receipt.open("xb") as f:
        f.write(encode(meta))
    try:
        result = p.create(payload)
    except Exception:
        result = p.find(name)
        if not result:
            raise
    if result["name"] != name:
        raise ValueError("Pod name mismatch")
    meta["id"] = result["id"]
    receipt.write_bytes(encode(meta))
    print("RunPod confirmed a single A40", meta["hourly"], result.get("status"), flush=True)


if __name__ == "__main__":
    main()
