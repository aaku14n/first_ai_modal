"""Launch E5-main only after its normalized data and three-pass CUDA gates pass."""

import base64
import csv
import io
import os
import secrets
import sys
import time
import traceback
import zipfile
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .main_probe import CHECK
from .main_stage import BASE, OUT, RUN, WORK, available, cloud, digest, encode, pack, read, secret, sha, write


def preconditions():
    checks = read(OUT / "device-check.json")
    assert checks["source"] == digest(OUT / "source.json") and checks["targets"] == digest(
        OUT / "staged8.npz"
    )
    assert "A40" in checks["device"]
    assert read(OUT / "level-check.json")["verified"] == 11748
    assert all(digest(OUT / k) == v for k, v in read(OUT / "audit.json")["files"].items())
    assert sorted(r["width"] for r in checks["latency"]) == [192, 256, 320]
    for r in checks["latency"]:
        assert (
            r["depth"] == 4
            and len(r["repeats"]) >= 3
            and all(len(s["clips"]) == 15 and max(s["idle_gpu_util_pct"]) <= 5 for s in r["repeats"])
        )
    assert checks.get("width") == max(r["width"] for r in checks["latency"] if r["passed"])
    if not checks["memorization"]["passed"] or checks["memorization"]["exact"] != 16:
        raise ValueError("Test A has not passed")
    assert (
        checks["reference"]["clips"] == 15 and checks["reference"] == read(OUT / "reference8/scores.json")[0]
    )
    assert read(CHECK / "released.json")["verified"]
    assert read(CHECK / "status.json")["stage"] == "complete"


def files():
    from .device_check import files as core

    paths = sorted(
        set(core())
        | {
            Path(x + ".py")
            for x in (
                "e5_prep/main_training",
                "e5_prep/main_asr",
                "e5_prep/main_checks",
                "flat_rasa/e5_levels",
                "flat_rasa/e5_audible",
                "flat_rasa/e5_preflight",
                "flat_rasa/e5_gate",
                "flat_rasa/e5_prosody",
                "flat_rasa/e5_before_main",
                "clip_registry/__init__",
                "clip_registry/export",
                "src/streaming_tts/e5_playback",
                "src/streaming_tts/syspin_frontend",
                "src/streaming_tts/text_frontend",
            )
        }
    )
    for p in paths:
        if not p.is_file() or p.is_symlink():
            raise ValueError(str(p))
        compile(p.read_bytes(), str(p), "exec")
    return paths


def launch(b, p):
    from e4_cloud.control import GPU, IMAGE

    preconditions()
    available(p)
    if p.get(read(CHECK / "allocation.json")["id"]) or (WORK / "allocation.json").exists():
        raise ValueError("Active or existing run")
    tag = secrets.token_hex(8)
    name = "tts-e5-main-" + tag
    prefix = "GPU_POC/streaming-tts/e5/training/e5-main/" + tag + "/"
    data = [
        (BASE / f, OUT / f) for f in [*read(OUT / "audit.json")["files"], "audit.json", "device-check.json"]
    ]
    entries = [(x, x) for x in files()] + data
    cloud = {str(dst): digest(path) for dst, path in entries}
    source = digest(OUT / "source.json")
    names = (
        ["progress", "preflight"]
        + [f"round-{n:02d}.pt" for n in range(1, 41)]
        + ["speech-" + str(n) for n in [*range(5, 41, 5), "best"]]
    )
    urls = {}
    for n in names:
        obj = b.blob(prefix + n + ".enc")
        urls[n] = [
            obj.generate_signed_url(
                version="v4",
                method=m,
                expiration=timedelta(hours=24),
                content_type="application/octet-stream" if m == "PUT" else None,
            )
            for m in ("PUT", "GET")
        ]
    assets = read(WORK / "assets.json")
    assets["url"] = b.blob(assets["name"]).generate_signed_url(
        version="v4", method="GET", expiration=timedelta(hours=4), generation=assets["generation"]
    )
    cfg = dict(
        source=source,
        urls=urls,
        files=cloud,
        assets=assets,
        audio_key=base64.b64encode(secret(WORK / "audio.key")).decode(),
    )
    job = WORK / "job.enc"
    key = secrets.token_bytes(32)
    with (WORK / (tag + ".key")).open("xb") as f:
        f.write(key)
    pack(job, "input/job", key, entries + [("private.json", encode(cfg))])
    blob = b.blob(prefix + "job.enc")
    blob.upload_from_filename(str(job), checksum="crc32c", if_generation_match=0, timeout=600)
    blob.reload()
    assert blob.size == job.stat().st_size
    url = blob.generate_signed_url(
        version="v4", method="GET", expiration=timedelta(hours=2), generation=str(blob.generation)
    )
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e5_prep.main_training")
        .replace("/workspace/e4", "/workspace/e5-main")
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
            E4_BUNDLE=url,
            E4_KEY=base64.b64encode(key).decode(),
            E4_SHA=digest(job),
            OMP_NUM_THREADS="3",
            HF_HUB_DISABLE_TELEMETRY="1",
        ),
    )
    meta = dict(name=name, tag=tag, prefix=prefix, source=source, job_sha=digest(job), files=cloud)
    path = WORK / "allocation.json"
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
    print("E5-main submitted", flush=True)


def watch(b, p):
    meta = read(WORK / "allocation.json")
    assert meta["name"] == "tts-e5-main-" + meta["tag"]
    cipher = AESGCM(secret(WORK / (meta["tag"] + ".key")))
    RUN.mkdir(parents=True, exist_ok=True)

    def get(name):
        obj = b.get_blob(meta["prefix"] + name + ".enc")
        if not obj:
            return None
        raw = obj.download_as_bytes(if_generation_match=obj.generation, timeout=180)
        return cipher.decrypt(raw[:12], raw[12:], name.encode())

    seen = set()
    previous = None
    from .approved import KEY, TELEMETRY
    from .events import Reporter
    from .storage import GCS, Vault
    from .training import Collector

    vault = Vault(GCS(), TELEMETRY, secret(KEY))
    with Reporter(vault, meta["source"][:20], "e5-main") as reporter:
        collector = Collector(reporter)
        while not (WORK / "released.json").exists():
            try:
                raw = get("progress")
                if not raw:
                    time.sleep(7)
                    continue
                import json

                obj = json.loads(raw)
                if obj["source"] != meta["source"]:
                    raise ValueError("Wrong job")
                write(WORK / "progress.json", obj)
                st = obj.get("status", {})
                v = (obj["stage"], st.get("updates"), len(obj["saved"]), len(obj["reports"]))
                if previous != v:
                    print(v, flush=True)
                    previous = v
                write(WORK / "checked.json", obj["saved"])
                # Build the run-specific queue from durable checkpoints only.
                queue = {}
                for n in range(20, 41, 5):
                    name = f"round-{n:02d}.pt"
                    if name in obj["saved"]:
                        queue[str(n)] = {"round": n, "file": name, "sha256": obj["saved"][name]}
                if obj["stage"] == "complete" and st.get("rounds"):
                    n = st["rounds"][-1]["best_round"]
                    name = f"round-{n:02d}.pt"
                    queue["best"] = {"round": n, "file": name, "sha256": obj["saved"][name]}
                write(
                    RUN / "speech-queue.json",
                    {"source": meta["source"], "complete": obj["stage"] == "complete", "checkpoints": queue},
                )
                if st:
                    st.update(backed_up=len(obj["saved"]))
                    write(RUN / "status.json", st)
                    if obj.get("info"):
                        write(RUN / "info.json", obj["info"])
                    if st.get("rounds"):
                        with (RUN / "metrics.tmp").open("w") as f:
                            w = csv.DictWriter(f, fieldnames=list(st["rounds"][0]))
                            w.writeheader()
                            w.writerows(st["rounds"])
                        (RUN / "metrics.tmp").replace(RUN / "metrics.csv")
                    try:
                        collector.poll(RUN)
                    except Exception as e:
                        print("Reporting retry", type(e).__name__, flush=True)
                for label, h in obj["reports"].items():
                    if label in seen:
                        continue
                    archive = get("speech-" + label)
                    assert sha(archive) == h
                    dest = RUN / "speech" / label
                    with zipfile.ZipFile(io.BytesIO(archive)) as z:
                        for k in z.namelist():
                            assert ".." not in Path(k).parts and not Path(k).is_absolute()
                            (dest / k).parent.mkdir(exist_ok=True, parents=True)
                            (dest / k).write_bytes(z.read(k))
                    seen.add(label)
                if obj["stage"] == "error":
                    (RUN / "trainer.log").write_text(obj["log"])
                    print("Worker failure. Inspect local log.", flush=True)
                    return
                if obj["stage"] == "complete":
                    cert = RUN / "verified.json"
                    if not cert.exists():
                        expected = {f"round-{r['round']:02d}.pt" for r in st["rounds"]}
                        assert expected and set(obj["saved"]) == expected
                        assert set(obj["reports"]) == seen
                        required = {str(r["round"]) for r in st["rounds"] if r["round"] % 5 == 0} | {"best"}
                        assert required == set(obj["reports"]) | set(obj["failed"])
                        # Speech reports can be recovered from verified round checkpoints.
                        write(RUN / "speech-pending.json", obj["failed"])
                        for n in {
                            len(st["rounds"]),
                            st["rounds"][-1]["best_round"],
                            min(st["rounds"], key=lambda r: r["validation_book1"])["round"],
                        }:
                            k = f"round-{n:02d}.pt"
                            raw = get(k)
                            assert sha(raw) == obj["saved"][k]
                            (RUN / k).write_bytes(raw)
                        (RUN / "trainer.log").write_text(obj["log"])
                        (RUN / "preflight.json").write_bytes(get("preflight"))
                        path = meta["prefix"].split("/e5/")[1] + "final/"
                        refs = {
                            k: vault.put(path + k, (RUN / k).read_bytes())
                            for k in [
                                "info.json",
                                "status.json",
                                "metrics.csv",
                                "trainer.log",
                                "preflight.json",
                            ]
                        }
                        receipt = dict(
                            checkpoints=obj["saved"],
                            speech=obj["reports"],
                            speech_pending=obj["failed"],
                            files=refs,
                            source=meta["source"],
                            package=meta["job_sha"],
                        )
                        vault.save(path + "verified", receipt)
                        assert vault.read(path + "verified") == receipt
                        write(cert, dict(receipt, verified_at=time.time()))
                        print(
                            "Training backups verified. Pending speech panels:",
                            len(obj["failed"]),
                            "Five minute release window.",
                            flush=True,
                        )
                    if (
                        time.time() >= read(cert)["verified_at"] + 300
                        and not (WORK / "keep-running").exists()
                    ):
                        if p.get(meta["id"]):
                            p.terminate(meta["id"], meta["name"])
                        if not p.get(meta["id"]):
                            write(WORK / "released.json", dict(verified=True, time=time.time()))
                            return
            except Exception as exc:
                print(
                    "Mirror retry",
                    type(exc).__name__,
                    traceback.extract_tb(exc.__traceback__)[-1].lineno,
                    flush=True,
                )
            time.sleep(7)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        if "--after-checks" in sys.argv:
            assert "--launch" in sys.argv
            active = read(CHECK / "allocation.json")["id"]
            deadline = time.monotonic() + 3600
            while not (CHECK / "released.json").exists():
                if (
                    time.monotonic() > deadline
                    or (WORK / "hold").exists()
                    or (WORK / "allocation.json").exists()
                    or read(CHECK / "allocation.json")["id"] != active
                ):
                    raise SystemExit("No launch. Check identity, hold or timeout.")
                time.sleep(10)
            if (
                read(CHECK / "allocation.json")["id"] != active
                or (WORK / "hold").exists()
                or read(CHECK / "released.json")["stage"] != "complete"
            ):
                raise SystemExit("No launch. Incomplete check.")
            preconditions()
        if "--validate" in sys.argv:
            from .approved import local_credentials

            local_credentials()
            print("Package source files", len(files()))
        else:
            b, p = cloud()
            if "--launch" in sys.argv:
                launch(b, p)
            watch(b, p)
    except Exception as exc:
        print(
            type(exc).__name__,
            [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-5:],
        )
        raise SystemExit(1) from None
