"""One encrypted pilot. Model weights stay on GCS until pulled by the single A40."""

import os, time, base64, secrets
from pathlib import Path
from datetime import timedelta
from e5_prep.storage import encode, secret, sha
from e5_prep.gpu_stage import BASE as MODELS
from e5_prep.main_stage import cloud
from e5_prep.launch import code_files
from e4_cloud.store import digest, pack
from .plan import ROOT, read, save


def _clearance_reference():
    ref = os.environ.get("SCRAPED_HI_CLEARANCE_REFERENCE", "").strip()
    if not ref:
        raise ValueError("Supply the verified scraped Hindi permission reference")
    return ref


def files():
    return sorted(
        set(code_files())
        | {
            Path(f + ".py")
            for f in (
                "e6_prep/__init__",
                "e6_prep/cloud",
                "e6_prep/engine",
                "e6_prep/rules",
                "e6_prep/shared_pool",
                "flat_rasa/e5_gaps",
                "flat_rasa/e5_punct",
                "flat_rasa/e5_levels",
                "src/streaming_tts/text_frontend",
                "src/streaming_tts/syspin_frontend",
            )
        }
    )


def pilot():
    cfg = read(ROOT / "job.json")
    if sha(encode(cfg)) != read(ROOT / "plan.json")["snapshot"]:
        raise ValueError("Snapshot changed")
    cfg["rows"] = [x for x in cfg["rows"] if x["audit"]]
    rows = cfg["rows"]
    if (
        len({r["clip_id"] for r in rows}) != 660
        or len(rows) != 660
        or not all(
            r["cleared"]
            and r["license_ref"] == _clearance_reference()
            and r["split"] == "train"
            and r["ref"]["name"].startswith("GPU_POC/streaming-tts/incoming/scraped-hi/")
            and r["ref"]["bucket"] == "voice-emotion"
            for r in rows
        )
    ):
        raise ValueError("Pilot membership")
    import random

    random.Random(cfg["profile"]["audit"]["seed"]).shuffle(rows)
    return cfg


def candidates():
    from .exclusions import BLOCKED, excluded
    import random

    source = read(ROOT / "job.json")
    if sha(encode(source)) != read(ROOT / "plan.json")["snapshot"]:
        raise ValueError("Intake snapshot changed")
    data = read(ROOT / "job.after-review.json")
    rows = data["rows"]
    source["rows"] = [r for r in source["rows"] if not excluded(r)]
    if data != source or len({r["clip_id"] for r in rows}) != len(rows) or len(rows) != 6570:
        raise ValueError("Candidate snapshot mismatch")
    if any(r["split"] != "train" or not r["cleared"] or r["license_ref"] != _clearance_reference()
           or r["ref"]["bucket"] != "voice-emotion" or not r["ref"]["generation"]
           or not r["ref"]["name"].startswith("GPU_POC/streaming-tts/incoming/scraped-hi/")
           for r in rows):
        raise ValueError("Unapproved source")
    data["profile"]["stage_candidates"] = True
    data["blocked_sha256"] = [r["sha256"] for r in BLOCKED]
    data["ctc_median"] = read(ROOT / "pilot-after-review.json")["pilot_median"]
    data["reviewed_marks"] = read(ROOT / "ec345515f5ee/reviewed-marks.json")["approved"]
    random.Random(data["profile"]["audit"]["seed"]).shuffle(rows)
    return data


def launch(b, p, full=False):
    from e4_cloud.control import GPU, IMAGE

    if (ROOT / "active.json").exists():
        raise ValueError("Reconcile previous worker first")
    data = candidates() if full else pilot()
    for f in files():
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
    loc = ROOT / tag
    loc.mkdir(mode=0o700)
    key = secrets.token_bytes(32)
    (loc / "key").write_bytes(key)
    root = "GPU_POC/streaming-tts/preparation/scraped-hi/" + tag + "/"

    def url(name, gen=None, put=False):
        return b.blob(name).generate_signed_url(
            version="v4",
            method="PUT" if put else "GET",
            expiration=timedelta(hours=12),
            generation=str(gen) if gen else None,
            content_type="application/octet-stream" if put else None,
        )

    names = ["progress", "diagnostic", "voices", "results"] + [
        "part-%03d" % (i + 1)
        for i in range(
            (len(data["rows"]) + data["profile"]["section_size"] - 1) // data["profile"]["section_size"]
        )
    ]
    cfg = dict(
        urls={r["ref"]["name"]: url(r["ref"]["name"], r["ref"]["generation"]) for r in data["rows"]},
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
    print("Verified package", len(cfg["hashes"]), len(cfg["urls"]), flush=True)
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e6_prep.cloud")
        .replace("/workspace/e4", "/workspace/e6")
    )
    name = ("tts-e6-prep-" if full else "tts-e6-pilot-") + tag
    meta = dict(
        name=name,
        total=len(data["rows"]),
        sections=len(names)-4,
        mode="preparation" if full else "pilot",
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
    with (ROOT / "active.json").open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception as exc:
        print("Capacity rejection", getattr(exc, "capacity", False), flush=True)
        pod = p.find(name)
        if not pod:
            raise
    if pod["name"] != name:
        raise ValueError("Unexpected pod")
    meta["id"] = pod["id"]
    save(ROOT / "active.json", meta)
    save(loc / "allocation.json", meta)
    print("One A40 accepted", pod.get("status"), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    os.umask(0o077)
    launch(*cloud(), full=parser.parse_args().prepare)
