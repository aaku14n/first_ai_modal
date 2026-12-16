"""One scoped RunPod benchmark. Staging is local unless --launch is explicitly supplied."""

import argparse
import base64
import os
import secrets
import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, pack
from flat_rasa.e5_data import ROOT
from flat_rasa.e5_latency import prepare
from flat_rasa.train_e5 import write

from .approved import local_credentials
from .process import MIMI, read
from .storage import encode

WORK = ROOT.parent / "device-private"


def files():
    local_credentials()
    from e4_cloud.control import code

    return sorted(
        set(p for p, _ in code())
        | {
            Path(s + ".py")
            for s in (
                "flat_rasa/e5_http",
                "src/streaming_tts/stream_http",
                "flat_rasa/e5_latency",
                "flat_rasa/e5_stream_eval",
                "flat_rasa/e5_reference",
                "flat_rasa/e5_eval_metrics",
                "flat_rasa/e5_data",
                "flat_rasa/e5_model",
                "flat_rasa/e5_plan",
                "flat_rasa/e5_punct",
                "flat_rasa/e5_gaps",
                "flat_rasa/train_e5",
                "e5_prep/__init__",
                "e5_prep/device_worker",
            )
        }
    )


def verify():
    with tempfile.TemporaryDirectory() as d:
        for file in files():
            dst = Path(d) / file
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(file.read_bytes())
        subprocess.run(
            [sys.executable, "-c", "import flat_rasa.e5_latency, e5_prep.device_worker"],
            cwd=d,
            env={**os.environ, "PYTHONPATH": ".:src"},
            check=True,
        )
    probe = prepare()
    assert len(probe["panel"]) == 15 and len(probe["probe"]) == 16
    print("Verified import and selected 15 validation prompts and 16 training probes", flush=True)
    return probe


def launch(b, p, probe, *, work=WORK, extra=()):
    from e4_cloud.control import GPU, IMAGE

    if (work / "allocation.json").exists():
        raise ValueError("Check the existing receipt before a new request")
    if not any(
        g["id"] == GPU and g["secure"] and g["price"]["secure"] <= 0.59
        for g in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
    ):
        raise ValueError("A40 unavailable at agreed rate")
    tag = secrets.token_hex(8)
    name = "tts-e5-check-" + tag
    prefix = "GPU_POC/streaming-tts/checks/" + tag + "/"
    key = secrets.token_bytes(32)
    (work / "key").write_bytes(key)
    output = b.blob(prefix + "result.enc")
    cfg = dict(
        audible=bool(extra),
        main_checks="parts" in probe,
        rescore=bool(probe.get("rescore")),
        result=output.generate_signed_url(
            version="v4", method="PUT", expiration=timedelta(hours=3), content_type="application/octet-stream"
        ),
        files={str(x): digest(x) for x in files() + list(extra)},
    )
    job = work / "probe.enc"
    pack(
        job,
        "input/job",
        key,
        [
            (p, p)
            for p in files()
            + list(extra)
            + ([] if "parts" in probe else [MIMI, MIMI.parent / read(MIMI)["filename"]])
        ]
        + [("private.json", encode(cfg)), ("probe.json", encode(probe))],
    )
    blob = b.blob(prefix + "job.enc")
    blob.upload_from_filename(str(job), checksum="crc32c", if_generation_match=0, timeout=600)
    blob.reload()
    if blob.size != job.stat().st_size:
        raise ValueError("Upload size mismatch")
    url = blob.generate_signed_url(
        version="v4", method="GET", expiration=timedelta(hours=2), generation=str(blob.generation)
    )
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e5_prep.device_worker")
        .replace("/workspace/e4", "/workspace/e5-check")
    )
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=30,
        entrypoint=["python", "-c", startup],
        cmd=[],
        ports=[],
        restarts={"policy": "NEVER", "terminateOnExit": False},
        gpu={"id": GPU, "count": 1, "minCudaVersion": "12.8", "minRamPerGpu": 31},
        env=dict(
            E4_BUNDLE=url,
            E4_KEY=base64.b64encode(key).decode(),
            E4_SHA=digest(job),
            OMP_NUM_THREADS="3",
            HF_HUB_DISABLE_TELEMETRY="1",
        ),
    )
    path = work / "allocation.json"
    meta = dict(name=name, result=output.name, source=probe["source"])
    with path.open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception:
        pod = p.find(name)
        if not pod:
            raise
    assert pod["name"] == name
    write(path, dict(meta, id=pod["id"]))
    print("Benchmark worker submitted")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    cmd = parser.add_mutually_exclusive_group()
    for choice in ("launch", "status", "release"):
        cmd.add_argument("--" + choice, action="store_true")
    args = parser.parse_args()
    if not args.status and not args.release:
        probe = verify()
        if not args.launch:
            return
    WORK.mkdir(mode=0o700, exist_ok=True)
    local_credentials()
    from e4_cloud.local import init

    b = init()
    from emotion_clips.core.runpod import RunPod

    p = RunPod()
    if args.launch:
        return launch(b, p, probe)
    meta = read(WORK / "allocation.json")
    pod = p.get(meta["id"])
    print("Pod state", pod and pod.get("status"), flush=True)
    if args.release:
        p.terminate(meta["id"], meta["name"])
        print("Release requested")
        return
    obj = b.get_blob(meta["result"])
    if not obj:
        return
    raw = obj.download_as_bytes(if_generation_match=obj.generation)
    import json

    status = json.loads(AESGCM((WORK / "key").read_bytes()).decrypt(raw[:12], raw[12:], b"e5-device"))
    write(WORK / "status.json", status)
    if status["stage"] == "complete":
        if status["source"] != meta["source"]:
            raise ValueError("Result source mismatch")
        write(ROOT / "device-check.json", status)
    print({k: v for k, v in status.items() if k not in ("latency", "summary", "source")})
    for r in status.get("latency", []):
        print({k: v for k, v in r.items() if k != "clips"})


if __name__ == "__main__":
    main()
