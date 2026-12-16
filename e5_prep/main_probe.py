"""One isolated A40. Stage, check results, verify decryption, release only this job."""

import base64
import io
import json
import os
import sys
import time
import traceback
import zipfile
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .approved import local_credentials
from .main_stage import BASE, OUT, WORK, cloud, digest, read, secret, sha, write

CHECK = WORK / "benchmark"


def start(b, p):
    from .device_check import launch

    batch = read(WORK / "inputs.json")
    assert batch["count"] == 11748 and batch["source"] == digest(BASE / "source.json")
    src = read(BASE / "source.json")
    rows = {r["clip_id"]: r for r in src["rows"]}
    assert len(rows) == 11748 and set(rows) == {k for r in batch["parts"] for k in r["members"]}
    root = Path("artifacts/clean-tts/wiki-depth/e5/e5-base")
    path = root / "round-39.pt"
    assert digest(path) == read(root / "verified.json")["checkpoints"][path.name]
    panel = read(BASE / "panel-ids.json")
    test = dict(
        weights=str(path),
        source=digest(path),
        vocab=len(src["vocab"]),
        panel=[dict(tokens=rows[k]["runtime_ids"], sentence=rows[k]["sentence_type"]) for k in panel],
    )

    def signed(r):
        return dict(
            r,
            url=b.blob(r["name"]).generate_signed_url(
                version="v4", method="GET", expiration=timedelta(hours=4), generation=r["generation"]
            ),
        )

    prefix = read(WORK / "batch.json")["prefix"]
    outputs = {}
    for tag in ("targets", "reference", "checks", "audible", "timing"):
        obj = b.blob(prefix + CHECK.name + "/" + tag + ".enc")
        outputs[tag] = [
            obj.generate_signed_url(
                version="v4",
                method=m,
                expiration=timedelta(hours=4),
                content_type="application/octet-stream" if m == "PUT" else None,
            )
            for m in ("PUT", "GET")
        ]
    probe = dict(
        base=test,
        source=batch["source"],
        parts=list(map(signed, batch["parts"])),
        assets=signed(read(WORK / "assets.json")),
        audio_key=base64.b64encode(secret(WORK / "audio.key")).decode(),
        outputs=outputs,
    )
    if "--reuse" in sys.argv:
        audit = read(OUT / "audit.json")
        assert read(OUT / "level-check.json")["verified"] == 11748
        assert all(digest(OUT / k) == v for k,v in audit["files"].items())
        probe["parts"] = []
        probe["reuse"] = read(CHECK / "received.json")["targets"]
        probe["reuse_source"] = digest(OUT / "source.json")
    files = (
        [
            Path(x + ".py")
            for x in [
                "e5_prep/main_checks",
                "e5_prep/main_asr",
                "flat_rasa/e5_audible",
                "flat_rasa/e5_levels",
                "src/streaming_tts/e5_playback",
            ]
        ]
        + [
            BASE / n
            for n in [
                "source.json",
                "filtered-split.json",
                "inventory-e5.json",
                "panel-ids.json",
                "review.json",
                "audit.json",
            ]
        ]
        + [path]
    )
    if probe.get("reuse"):
        files.extend(OUT / k for k in [*audit["files"], "audit.json"])
    launch(b, p, probe, work=CHECK, extra=files)


def watch(b, p):
    meta = read(CHECK / "allocation.json")
    assert meta["name"].startswith("tts-e5-check-")
    prefix = read(WORK / "batch.json")["prefix"]
    cipher = AESGCM(secret(CHECK / "key"))
    data = AESGCM(secret(WORK / "audio.key"))
    recorded = read(CHECK / "received.json") if (CHECK / "received.json").exists() else {}
    previous = None
    while True:
        try:
            pod = p.get(meta["id"])
            if pod and pod["name"] != meta["name"]:
                raise ValueError("Unexpected pod")
            obj = b.get_blob(meta["result"])
            status = {}
            if obj:
                raw = obj.download_as_bytes(if_generation_match=obj.generation)
                status = json.loads(cipher.decrypt(raw[:12], raw[12:], b"e5-device"))
                write(CHECK / "status.json", {k:v for k,v in status.items() if k!="detail"})
                if status.get("detail"):
                    write(CHECK / "diagnostic.json", {"detail":status["detail"]})
            stage = status.get("stage")
            event = (
                pod and pod["status"],
                stage,
                status.get("done"),
                status.get("width"),
                status.get("repeat"),
                status.get("progress", {}).get("step"),
            )
            if event != previous:
                print(event, status.get("error"), status.get("file"), status.get("line"), flush=True)
                previous = event
            for tag, h in status.get("hashes", {}).items():
                if recorded.get(tag) == h:
                    continue
                obj = b.get_blob(prefix + CHECK.name + "/" + tag + ".enc")
                raw = obj.download_as_bytes(if_generation_match=obj.generation)
                clear = data.decrypt(raw[:12], raw[12:], tag.encode())
                assert sha(clear) == h
                with zipfile.ZipFile(io.BytesIO(clear)) as z:
                    for name in z.namelist():
                        rel = Path(name).relative_to(BASE)
                        assert ".." not in rel.parts and rel.suffix in (".json", ".npz", ".csv", ".wav")
                        target = OUT / rel
                        target.parent.mkdir(exist_ok=True, parents=True)
                        target.write_bytes(z.read(name))
                        assert digest(target) == sha(z.read(name))
                recorded[tag] = h
                write(CHECK / "received.json", recorded)
                print("Saved and verified", tag, flush=True)
            if stage in ("complete", "error") or (pod and pod["status"] in ("EXITED", "TERMINATED")):
                if stage == "complete":
                    assert status["source"] == meta["source"] and {"checks","reference","targets","audible"} <= set(recorded)
                if pod:
                    p.terminate(meta["id"], meta["name"])
                if not p.get(meta["id"]):
                    write(CHECK / "released.json", dict(verified=True, stage=stage, time=time.time()))
                    print("Benchmark released", stage, flush=True)
                    return
            elif not pod:
                print("Pod absent", flush=True)
                return
        except Exception as e:
            print(
                "Watch retry", type(e).__name__, traceback.extract_tb(e.__traceback__)[-1].lineno, flush=True
            )
        time.sleep(6)


if __name__ == "__main__":
    os.umask(0o077)
    CHECK.mkdir(parents=True, exist_ok=True)
    if "--launch" in sys.argv and "--reuse" in sys.argv and (CHECK/"allocation.json").is_file():
        assert read(CHECK/"released.json")["verified"] and read(CHECK/"status.json")["stage"] == "error"
        archive = CHECK.with_name("benchmark-history-" + str(int(time.time())))
        CHECK.rename(archive)
        CHECK.mkdir(mode=0o700)
        write(CHECK/"received.json", {"targets":read(archive/"received.json")["targets"]})
    try:
        local_credentials()
        b, p = cloud()
        if "--launch" in sys.argv:
            start(b, p)
        watch(b, p)
    except Exception as exc:
        print(
            type(exc).__name__,
            [(Path(t.filename).name, t.lineno) for t in traceback.extract_tb(exc.__traceback__)][-6:],
        )
        raise SystemExit(1)
