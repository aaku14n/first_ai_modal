"""Scoped E4 RunPod control. One secure A40, bounded clock, no credentials on the worker."""

import argparse
import base64
import json
import secrets
import time
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .local import LOCAL, init, key, prefix, read, save
from .store import digest, unpack

GPU = "NVIDIA A40"
IMAGE = "runpod/pytorch@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851"


def code():
    files = ["phoneme_targets", "phoneme_data", "scratch_align_grid", "phone_quality", "prepare_clean_phones"]
    for folder, modules in {
        "src/streaming_tts": "__init__ monitoring run_naming codec data hindi_phones",
        "flat_rasa": "__init__ syspin syspin_features settings model tuned depth_model e2_model "
        "position e2b_data e2c e2d experiment_zero prepare word_guide phone_guide train train_e2 "
        "train_depth train_e4 test_e4 e3_speech e3_audio e2_score score_speech",
        "clean_tts": "__init__ data live train model",
        "e4_cloud": "__init__ worker speech store",
    }.items():
        files.extend(folder + "/" + name for name in modules.split())
    paths = sorted({Path(s + ".py") for s in files} | set(Path("flat_rasa").glob("e4_*.py")))
    if Path("e4_cloud/training.py").exists():
        paths.append(Path("e4_cloud/training.py"))
    for p in paths:
        assert p.is_file() and not p.is_symlink()
        yield p, p


def receipt(phase):
    return LOCAL / (phase + "-allocation.json")


def launch(bucket, p, phase):
    plan = receipt(phase)
    if plan.exists():
        raise RuntimeError("Existing job. Reconcile its state first.")
    catalog = p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
    gpu = next(g for g in catalog if g["id"] == GPU and g["secure"] and g["price"]["secure"] <= 0.59)
    expiry = timedelta(hours=24)

    def url(obj, method="GET"):
        return bucket.blob(prefix() + obj + ".enc").generate_signed_url(
            version="v4",
            expiration=expiry,
            method=method,
            **({"content_type": "application/octet-stream"} if method == "PUT" else {}),
        )

    targets = (
        ["processed/data", "processed/timing", "processed/whisper"]
        if phase == "prep"
        else ["training/encoded", "training/trial", "training/final"]
        + [f"training/view-{i:02}" for i in range(1, 41)]
        + [f"training/round-{i:02}" for i in range(1, 41)]
        + [f"training/speech-{i}" for i in [10, 20, 30, 40, "best"]]
    )
    puts = {
        name: url(phase + "/" + name if name in ("diagnostic", "progress") else name, "PUT")
        for name in targets + ["diagnostic", "progress"]
    }
    if phase == "train":
        from .local import stage

        gate = read(LOCAL / "received/artifacts/syspin-hi-f-10h-e4/combined/batch1/pending.json")
        if (
            gate["training_count"] != 4535
            or gate["needs_recode"] != 293
            or {k for k, v in gate["checks"].items() if not v} != {"encoded"}
        ):
            raise RuntimeError("Preparation gate has failed")
        receipt_path = Path("artifacts/mimi/receipt.json")
        spec = read(receipt_path)
        weights = receipt_path.parent / spec["filename"]
        assert digest(weights) == spec["sha256"]
        stage(bucket, "input/mimi", [(f, f) for f in [receipt_path, weights]])
    reuse = phase == "train" and all(
        (LOCAL / f"training-{part}.json").is_file() for part in ("encoded", "trial")
    )
    gets = {
        name: dict(url=url(name), sha256=read(LOCAL / (name.replace("/", "-") + ".json"))["sha256"])
        for name in (
            ["input/media", "input/asr", "input/audit-502"]
            + (["processed/timing"] if (LOCAL / "processed-timing.json").exists() else [])
            if phase == "prep"
            else ["input/media", "processed/batch1", "input/asr", "input/mimi"]
            + (["training/encoded", "training/trial"] if reuse else [])
        )
    }
    if phase == "train":
        result = read(LOCAL / "received/artifacts/syspin-hi-f-10h-e4/combined/batch1/pending.json")
        previous = read(receipt("prep"))
        old = p.get(previous["id"])
        if old and old.get("status") not in ("EXITED", "TERMINATED", "STOPPED"):
            raise RuntimeError("Another preparation worker still exists")
        assert result["source"] == digest(Path("artifacts/syspin-hi-f-10h-e4/combined/batch1/source.json"))
    files = list(code())
    hashes = {str(path): digest(src) for path, src in files}
    save(LOCAL / (phase + "-code.json"), hashes)
    cfg = dict(phase=phase, gets=gets, puts=puts, hashes=hashes)
    from .store import pack

    job = LOCAL / (phase + "-package.enc")
    pack(job, "input/job", key(), [*files, ("private.json", json.dumps(cfg).encode())])
    obj = "input/job-" + phase + "-" + secrets.token_hex(4)
    b = bucket.blob(prefix() + obj + ".enc")
    b.upload_from_filename(
        str(job), content_type="application/octet-stream", checksum="crc32c", if_generation_match=0
    )
    assert digest(job) == __import__("hashlib").sha256(b.download_as_bytes()).hexdigest()
    name = "syspin-e4-" + phase + "-" + secrets.token_hex(5)
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=40,
        entrypoint=["python", "-c", Path("e4_cloud/bootstrap.py").read_text()],
        cmd=[],
        ports=[],
        restarts={"policy": "NEVER", "terminateOnExit": True},
        gpu={"id": GPU, "count": 1, "minCudaVersion": "12.8", "minRamPerGpu": 31},
        env=dict(
            E4_BUNDLE=url(obj),
            E4_SHA=digest(job),
            E4_KEY=base64.b64encode(key()).decode(),
            HF_HUB_ENABLE_HF_TRANSFER="0",
            HF_HUB_DISABLE_TELEMETRY="1",
            HF_HUB_DISABLE_XET="1",
            OMP_NUM_THREADS="3",
        ),
    )
    meta = dict(
        name=name,
        phase=phase,
        created=time.time(),
        deadline=None,
        hourly=gpu["price"]["secure"],
        package=obj,
    )
    save(plan, meta)
    try:
        r = p.create(payload)
    except Exception:
        r = p.find(name)
        if not r:
            raise
    assert r["name"] == name
    meta.update(id=r["id"])
    save(plan, meta)
    print(phase, GPU, r.get("status"), meta["hourly"], "USD per hour", "no wall clock cutoff")


def pulse(bucket, phase):
    b = bucket.blob(prefix() + phase + "/progress.enc")
    if not b.exists():
        return {}
    b.reload()
    buf = b.download_as_bytes(if_generation_match=b.generation)
    x = json.loads(AESGCM(key()).decrypt(buf[:12], buf[12:], b"progress"))
    save(LOCAL / (phase + "-verified.json"), x)
    return x


def pull(bucket, name):
    b = bucket.blob(prefix() + name + ".enc")
    b.reload()
    out = LOCAL / (name.replace("/", "-") + ".enc")
    b.download_to_filename(str(out), checksum="crc32c", if_generation_match=b.generation)
    unpack(out, LOCAL / "received", "diagnostic" if name.endswith("/diagnostic") else name, key())
    save(out.with_suffix(".json"), dict(name=name, sha256=digest(out), generation=b.generation, bytes=b.size))
    print("Verified and restored", name, b.size, "bytes")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["prep", "train"])
    parser.add_argument("task", choices=["launch", "status", "collect", "release", "watch"])
    a = parser.parse_args()
    bucket = init()
    from emotion_clips.core.runpod import RunPod

    p = RunPod()
    if a.task == "launch":
        return launch(bucket, p, a.phase)
    plan = receipt(a.phase)
    meta = read(plan)

    def current():
        r = p.get(meta["id"]) if meta.get("id") else p.find(meta["name"])
        if r:
            assert r["name"] == meta["name"]
        return r

    if a.task == "release":
        r = current()
        if r:
            p.terminate(r["id"], meta["name"])
            for _ in range(20):
                r = current()
                if not r or r["status"] in ("EXITED", "TERMINATED", "STOPPED"):
                    break
                time.sleep(2)
        if r and r["status"] not in ("EXITED", "TERMINATED", "STOPPED"):
            raise RuntimeError("Shutdown not confirmed")
        meta["released"] = time.time()
        save(plan, meta)
        print("No active pod for this allocation")
        return
    while True:
        r = current()
        status = (r or {}).get("status", "absent")
        x = pulse(bucket, a.phase)
        if x.get("stamp", 0) < meta["created"]:
            x = {}
        if a.phase == "prep" and a.task != "status":
            for part in ("processed/timing", "processed/whisper"):
                if (
                    not (LOCAL / (part.replace("/", "-") + ".json")).exists()
                    and (obj := bucket.get_blob(prefix() + part + ".enc")) is not None
                    and obj.updated.timestamp() >= meta["created"]
                ):
                    pull(bucket, part)
        print(((r or {}).get("runtime") or {}).get("gpus"), flush=True)
        print(
            status,
            x.get("stage"),
            x.get("pass"),
            x.get("whisper", {}).get("scored"),
            x.get("outcome"),
            x.get("training", {}).get("phase"),
            x.get("error"),
            flush=True,
        )
        if a.task == "status":
            return
        if (
            a.task != "watch"
            or x.get("stage") in ("complete", "error")
            or status in ("EXITED", "STOPPED", "TERMINATED", "absent")
        ):
            break
        time.sleep(30)
    if x.get("stage") == "error":
        pull(bucket, a.phase + "/diagnostic")
    elif x.get("stage") == "complete":
        pull(bucket, "processed/data" if a.phase == "prep" else "training/final")
    else:
        print("No finished upload yet")


if __name__ == "__main__":
    main()
