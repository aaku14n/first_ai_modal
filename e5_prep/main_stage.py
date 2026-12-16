"""Host side only. Repack exact approved FLACs under per-run encryption with no test IDs."""

import base64
import io
import json
import os
import secrets
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import google_crc32c

from e4_cloud.store import digest, pack

from .approved import local_credentials
from .gpu_stage import BASE as INBOX
from .storage import encode, secret, sha

WORK = Path("artifacts/syspin-e5/main-private")
BASE = WORK.parent / "fresh"
OUT = WORK.parent / "normalized-main"
RUN = Path("artifacts/clean-tts/wiki-depth/e5/e5-main")


def read(f):
    return json.loads(f.read_bytes())


def write(f, obj):
    tmp = f.with_suffix(".pending")
    tmp.write_bytes(encode(obj))
    tmp.replace(f)


def cloud():
    local_credentials()
    from e4_cloud.local import init

    b = init()
    from emotion_clips.core.runpod import RunPod

    return b, RunPod()


def available(p):
    from e4_cloud.control import GPU

    gpu = next(
        g
        for g in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
        if g["id"] == GPU and g["secure"] and g["price"]["secure"] <= 0.59
    )
    print("Secure", gpu["id"], gpu["price"]["secure"], flush=True)


def waves():
    from .process import B
    from .receive import contents

    for item in read(B / "source.json")["rows"]:
        yield item["clip_id"], Path(item["audio"]).read_bytes()
    passed = {r["clip_id"]: r["section"] for r in read(INBOX / "passed.json")}
    for sec in sorted(set(passed.values())):
        d = contents(sec)
        with zipfile.ZipFile(io.BytesIO(d["audio"])) as z:
            for row in json.loads(d["labels"]):
                k = row["clip_id"]
                if passed.get(k) == sec:
                    yield k, z.read(k + ".flac")


def stage():
    os.umask(0o077)
    WORK.mkdir(exist_ok=True, parents=True)
    b, p = cloud()
    available(p)
    old = read(BASE.parent / "base-private/allocation.json")
    print("Old pod live", bool(p.get(old["id"])), flush=True)
    cfg = WORK / "batch.json"
    if not cfg.exists():
        write(cfg, dict(prefix="GPU_POC/streaming-tts/e5/normalized/" + secrets.token_hex(8) + "/"))
    prefix = read(cfg)["prefix"]
    keyfile = WORK / "audio.key"
    if not keyfile.exists():
        with keyfile.open("xb") as f:
            f.write(secrets.token_bytes(32))
    key = secret(keyfile)
    rows = {r["clip_id"]: r for r in read(BASE / "source.json")["rows"]}
    split = read(BASE / "filtered-split.json")
    assert (
        set(rows) == set(split["train"] + split["validation"])
        and not set(rows) & set(split["test"])
        and len(rows) == 11748
    )

    def upload(i, batch):
        name = f"clips-{i:03d}"
        path = WORK / (name + ".enc")
        rec = WORK / (name + ".json")
        if rec.exists():
            prev = read(rec)
            assert prev["members"] == [k for k, _ in batch]
            obj = b.get_blob(prev["name"])
            if obj and str(obj.generation) == str(prev["generation"]) and obj.crc32c == prev["crc"]:
                return prev
        pack(path, name, key, [(k + ".flac", buf) for k, buf in batch])
        obj = b.blob(prefix + name + ".enc", chunk_size=8 * 1024 * 1024)
        crc = base64.b64encode(google_crc32c.Checksum(path.read_bytes()).digest()).decode()
        obj.upload_from_filename(str(path), if_generation_match=0, checksum="crc32c", timeout=450)
        obj.reload()
        assert obj.size == path.stat().st_size and obj.crc32c == crc
        val = dict(
            name=obj.name,
            tag=name,
            generation=str(obj.generation),
            crc=crc,
            sha=digest(path),
            members=[k for k, _ in batch],
        )
        write(rec, val)
        path.unlink()
        print("Cloud verified", name, len(batch), flush=True)
        return val

    pending = []
    seen = set()
    batch = []
    with ThreadPoolExecutor(4) as pool:
        for k, raw in waves():
            if k not in rows or k in seen or sha(raw) != rows[k]["audio_sha256"]:
                raise ValueError(k)
            seen.add(k)
            batch.append((k, raw))
            if len(batch) == 250 or len(seen) == len(rows):
                pending.append(pool.submit(upload, len(pending), batch))
                batch = []
                if len(pending) >= 5:
                    pending[-5].result()
        parts = [v.result() for v in pending]
    assert seen == set(rows) and not batch
    write(WORK / "inputs.json", dict(parts=parts, count=len(seen), source=digest(BASE / "source.json")))
    print("ALL VERIFIED", len(seen), flush=True)


if __name__ == "__main__":
    try:
        stage()
    except Exception as e:
        import traceback

        print(
            type(e).__name__,
            [(Path(t.filename).name, t.lineno) for t in traceback.extract_tb(e.__traceback__)][-6:],
            flush=True,
        )
        raise SystemExit(1)
