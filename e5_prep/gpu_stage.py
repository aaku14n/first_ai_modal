"""Materialize the private frozen input list and approved model assets before GPU rental."""

import csv
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .approved import FOLDER, local_credentials
from .catalog import index
from .storage import GCS, encode, secret

BASE = FOLDER / "gpu20h"
SNAP = "b7da61eab5b22418b099"
PREFIX = "GPU_POC/streaming-tts/preparation/2026-12-15/" + SNAP + "/"
BUCKET = "voice-emotion"


def stage_models(b):
    from e4_cloud.audit_inputs import asr
    from e4_cloud.store import digest, pack

    from .process import MIMI, D, read

    assets = [
        (Path("assets") / p.name, p) for p in [MIMI, MIMI.parent / read(MIMI)["filename"], D / "aligner.pt"]
    ]
    inputs = list(asr()) + assets
    f = BASE / "models.enc"
    if not f.is_file():
        tmp = f.with_suffix(".tmp")
        pack(tmp, "models", secret(BASE / "key"), inputs)
        tmp.replace(f)
    blob = b.blob(PREFIX + "models.enc", chunk_size=16 * 1024 * 1024)
    if not blob.exists():
        blob.upload_from_filename(str(f), checksum="crc32c", if_generation_match=0, timeout=450)
    blob.reload()
    import base64

    import google_crc32c

    crc = google_crc32c.Checksum()
    with f.open("rb") as stream:
        for buf in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            crc.update(buf)
    if blob.crc32c != base64.b64encode(crc.digest()).decode() or blob.size != f.stat().st_size:
        raise ValueError("Model staging mismatch")
    (BASE / "models.json").write_bytes(
        encode(dict(name=blob.name, generation=int(blob.generation), sha=digest(f)))
    )
    print("Encrypted assets verified", blob.size, flush=True)


def stage_rows(store):
    import soundfile as sf

    from e4_cloud.inbox import DEST as SRC

    from .pipeline import remember
    from .process import BASE as DATA
    from .process import B, pcm_digest, previous, read

    rows, summary = index(store, ["gs://voice-emotion/" + SRC])
    if summary["snapshot"] != SNAP or not summary["complete"] or len(rows) != 8291:
        raise ValueError("Reconcile changed incoming folder before launch")
    old, vocab, speakers, codec = previous()
    reserved = read(DATA / "reserved-test/source.json")
    if set(reserved["files"]) & {r["clip_id"] for r in rows}:
        raise ValueError("Test ID in intake")
    seen = {name: set() for name in ("id", "source", "audio", "pcm", "text")}
    for r, p in old:
        r["pcm_sha256"] = pcm_digest(sf.read(p)[0])
        remember(seen, r)
    with (Path("artifacts/clip-registry") / ("intake-" + SNAP) / "review.csv").open() as f:
        held = {r["clip_id"]: r["reason"] for r in csv.DictReader(f)}
    if len(held) != 50:
        raise ValueError("Review list changed")
    for row in rows:
        row["speaker_id"] = speakers[row["speaker"]]
        if row["clip_id"] in held:
            row["flags"].append(held[row["clip_id"]])
    cfg = dict(
        rows=rows,
        seen={k: sorted(v) for k, v in seen.items()},
        vocab=vocab,
        codec=codec,
        ctc_median=read(B / "timing-summary.json")["median"],
    )
    (BASE / "data.json").write_bytes(encode(cfg))
    print("Verified source inventory", len(rows), "held", len(held), flush=True)


def main():
    os.umask(0o077)
    local_credentials()
    BASE.mkdir(parents=True, mode=0o700, exist_ok=True)
    if not (BASE / "key").exists():
        with (BASE / "key").open("xb") as file:
            file.write(secrets.token_bytes(32))
    store = GCS()
    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(stage_models, store.client.bucket(BUCKET))
        stage_rows(store)
        a.result()


if __name__ == "__main__":
    main()
