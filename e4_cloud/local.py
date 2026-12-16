"""Stage only E4 sources. No reserved test audio, environment files or service keys."""

import json
import os
import secrets
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.cloud import storage

from .store import digest, pack

ROOT = Path.cwd()
BASE = Path("artifacts/syspin-hi-f-10h-e4")
D = BASE / "combined"
LOCAL = BASE / "cloud-control"
PRIVATE = LOCAL / "private"
BUCKET = "voice-emotion"


def init():
    os.umask(0o077)
    PRIVATE.mkdir(exist_ok=True, parents=True, mode=0o700)
    p = PRIVATE / "e4.key"
    if not p.exists():
        with p.open("xb") as f:
            f.write(secrets.token_bytes(32))
    assert p.stat().st_mode & 0o077 == 0 and p.stat().st_size == 32
    p = LOCAL / "prefix.txt"
    if not p.exists():
        with p.open("x") as f:
            f.write("GPU_POC/streaming-tts/e4/" + secrets.token_hex(8) + "/")
    load_dotenv("../emotion_studio/.env")
    sys.path.insert(0, "../emotion_studio/backend/src")
    return storage.Client().bucket(BUCKET)


def key():
    return (PRIVATE / "e4.key").read_bytes()


def prefix():
    return (LOCAL / "prefix.txt").read_text()


def read(p):
    return json.loads(p.read_text())


def save(p, obj):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(p)


def inputs():
    d = read(D / "source.json")
    rows = {r["clip_id"]: r for r in d["rows"] if r["split"] in ["train", "validation"]}
    panel = read(D / "whisper-panel.json")
    assert len(rows) == 5134 and len(panel) == 300 and not set(rows).intersection(d["test_ids"])
    for r in rows.values():
        p = Path(r["audio"])
        assert p.is_relative_to(BASE) and digest(p) == r["audio_sha256"]
        yield p, p
    for k in panel:
        r = rows[k]
        assert r["split"] == "train"
        part = "extra_2h" if r.get("extra_2h") else "5h" if r.get("e3_only") else "10h"
        p = Path.home() / "Downloads" / ("syspin_hi_f_" + part) / "wavs" / (k + ".wav")
        assert digest(p) == r["source_sha256"]
        yield D / "raw" / (k + ".wav"), p
    for name in [
        "source.json",
        "staged8.json",
        "staged8.npz",
        "targets4.npz",
        "codes-verified.json",
        "phones.jsonl",
        "whisper-panel.json",
        "audio-checks.json",
    ]:
        yield D / name, D / name
    for name in [
        "inventory.json",
        "speakers.json",
        "e4-settings.plan.json",
        "validation/e3-validation.json",
        "validation/test-reserved.json",
        "validation/panel-ids.json",
        "extra-2h-audit/clips.csv",
        "extra-2h-audit/summary.json",
    ]:
        yield BASE / name, BASE / name
    for mode in read(D / "e3-comparison/manifest.json")["modes"]:
        for i in range(15):
            p = D / "e3-comparison" / f"{mode}-{i:02}.wav"
            yield p, p
    yield D / "e3-comparison/manifest.json", D / "e3-comparison/manifest.json"
    for p in (BASE / "validation").glob("check-*-*.wav"):
        yield p, p


def stage(bucket, name, entries, *, destination=None):
    from google.cloud.storage.retry import DEFAULT_RETRY

    obj = (prefix() if destination is None else destination) + name + ".enc"
    f = LOCAL / (name.replace("/", "-") + ".enc")
    receipt = f.with_suffix(".json")
    blob = bucket.blob(obj, chunk_size=8 * 1024 * 1024)
    if receipt.exists():
        saved = read(receipt)
        blob.reload()
        assert (
            blob.generation == saved["generation"]
            and blob.crc32c == saved["crc32c"]
            and blob.metadata["sha256"] == saved["sha256"]
        )
        return saved
    count = pack(f, name, key(), entries)
    h = digest(f)
    print("Encrypted", count, "entries", f.stat().st_size, "bytes", flush=True)
    blob.metadata = {"sha256": h}
    blob.upload_from_filename(
        str(f),
        content_type="application/octet-stream",
        if_generation_match=0,
        checksum="crc32c",
        timeout=180,
        retry=DEFAULT_RETRY.with_deadline(600),
    )
    blob.reload()
    assert blob.size == f.stat().st_size and blob.metadata["sha256"] == h
    assert blob.download_as_bytes(start=0, end=63, if_generation_match=blob.generation) == f.open("rb").read(
        64
    )
    info = dict(
        name=name, count=count, sha256=h, bytes=blob.size, generation=blob.generation, crc32c=blob.crc32c
    )
    save(receipt, info)
    print("Verified encrypted object", name, blob.size, flush=True)
    return info


if __name__ == "__main__":
    bucket = init()
    stage(bucket, "input/media", inputs())
