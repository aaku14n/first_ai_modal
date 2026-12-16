"""Publish approved E4 training inputs as one authenticated bundle per clip."""

import argparse
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .events import Reporter
from .storage import GCS, Vault, encode, secret, sha

DEST = "gs://voice-emotion/GPU_POC/streaming-tts"
TELEMETRY = DEST + "/e5"
DATE = "2026-12-15"
ROOT = "training-ready"
INDEX = "dataset-index/e4"
FOLDER = Path("artifacts/clip-registry") / ROOT / f"round-01-{DATE}"
KEY = Path("artifacts/clip-registry/e5.key")
BATCH = 1000


def bundle(row, audio, codes):
    from .process import validate

    if row["split"] != "train" or sha(audio) != row["audio_sha256"]:
        raise ValueError("Unapproved split or changed audio")
    info = sf.info(io.BytesIO(audio))
    if (
        info.frames != row["samples"]
        or info.samplerate != 24000
        or info.channels != 1
        or info.format != "FLAC"
    ):
        raise ValueError("Unexpected audio format")
    validate(row, codes)
    buf = io.BytesIO()
    c = io.BytesIO()
    np.save(c, codes, allow_pickle=False)
    with zipfile.ZipFile(buf, "w") as z:
        for key, raw in [
            ("recording.flac", audio),
            ("transcript.json", encode(row)),
            ("mimi8.npy", c.getvalue()),
        ]:
            z.writestr(zipfile.ZipInfo(key), raw)
    return buf.getvalue()


def path_for(number, clip_id, state="approved"):
    if (
        state not in ("approved", "review")
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", clip_id)
        or not 1 <= number <= 9999
    ):
        raise ValueError("Invalid batch, clip or stage")
    parent = ROOT if state == "approved" else "review"
    return f"{parent}/batch-{number:04d}/{clip_id}.zip"


def verified_put(v, number, row, path, codes):
    k = row["clip_id"]
    body = bundle(row, path.read_bytes(), codes)
    name = path_for(number, k)
    for attempt in range(5):
        try:
            ref = v.put(name, body)
            return dict(clip_id=k, file=ref, samples=row["samples"])
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def collect():
    from .process import BASE, B, previous, read

    data, vocab, speakers, codec = previous()
    split = read(B / "filtered-split.json")
    approved = sorted([(r, p) for r, p in data if r["split"] == "train"], key=lambda item: item[0]["clip_id"])
    ids = [r["clip_id"] for r, p in approved]
    if (
        len(ids) != 4535
        or len(set(ids)) != 4535
        or set(ids) != set(split["train"])
        or set(ids)
        & (
            set(split["validation"])
            | set(split["test"])
            | set(read(BASE / "reserved-test/source.json")["files"])
        )
    ):
        raise ValueError("Split mismatch")
    return approved, dict(vocab=vocab, speakers=speakers, codec=codec)


def emit_index(events, number, items):
    entries = [
        dict(
            clip_id=r["clip_id"],
            generation=r["file"]["generation"],
            sha256=r["file"]["sha256"],
            samples=r["samples"],
        )
        for r in items
    ]
    events.emit(
        "dataset_files",
        metrics=dict(
            batch=number, prefix=DEST + f"/{ROOT}/batch-{number:04d}/", suffix=".zip.enc", files=entries
        ),
    )


def publish(v, events, workers):
    from .process import B

    approved, config = collect()
    count = len(approved)
    meta = dict(
        date=DATE,
        round=1,
        origin="E4",
        role="approved training inputs",
        initialization="fresh",
        max_batch=BATCH,
        total=count,
        counts=[len(approved[i : i + BATCH]) for i in range(0, count, BATCH)],
        ordered_ids_sha256=sha(encode([r["clip_id"] for r, p in approved])),
        config=config,
    )
    v.save(INDEX + "/plan", meta)
    FOLDER.mkdir(parents=True, exist_ok=True, mode=0o700)

    def report(kind, n, number):
        d = dict(uploaded=n, total=count, batch=number, training_started=False)
        tmp = FOLDER / "progress.part"
        tmp.write_bytes(encode(dict(**d, time=time.time(), stage=kind)))
        tmp.replace(FOLDER / "progress.json")
        events.emit(kind, metrics=d)
        print(kind, n, "of", count, "batch", number, flush=True)

    report("upload_started", 0, 1)
    receipts = []
    with np.load(B / "staged8.npz", allow_pickle=False) as archive, ThreadPoolExecutor(workers) as pool:
        for i in range(0, count, BATCH):
            number = i // BATCH + 1
            block = approved[i : i + BATCH]
            prefix = f"{INDEX}/batch-{number:04d}"
            if any(v.store.list("gs://" + v.bucket + "/" + v.prefix + f"review/batch-{number:04d}/")):
                raise ValueError("A review exists. Do not republish a revised batch.")
            items = []
            for j in range(0, len(block), 50):
                tasks = [
                    pool.submit(verified_put, v, number, r, p, archive[r["clip_id"]])
                    for r, p in block[j : j + 50]
                ]
                for t in tasks:
                    items.append(t.result())
                report("upload_progress", i + len(items), number)
            result = dict(batch=number, count=len(items), objects=items)
            ref = v.save(prefix + "/initial-receipt", result)
            receipts.append(ref)
            emit_index(events, number, items)
            report("batch_uploaded", i + len(items), number)
    v.save(INDEX + "/initial-upload", dict(total=count, batches=receipts, plan=sha(encode(meta))))
    report("upload_complete", count, len(receipts))


def local_credentials():
    # The Mac checkout keeps dotenv with the adjacent Voice Lab backend.
    import sys

    try:
        from dotenv import load_dotenv
    except ImportError:
        lib = (
            Path("../emotion_studio/backend/.venv/lib")
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        if not (lib / "dotenv/__init__.py").is_file():
            return
        sys.path.append(str(lib.resolve()))
        from dotenv import load_dotenv
    load_dotenv("../emotion_studio/.env")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    local_credentials()
    v = Vault(GCS(), DEST, secret(KEY))
    with Reporter(Vault(v.store, TELEMETRY, secret(KEY)), "round1-20261215", "approved-e4-shared") as ev:
        try:
            publish(v, ev, args.workers)
        except Exception as e:
            ev.emit("upload_failed", metrics={"error_type": type(e).__name__})
            raise


if __name__ == "__main__":
    main()
