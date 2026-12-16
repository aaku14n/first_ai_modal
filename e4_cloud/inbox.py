"""Create resumable, authenticated SYSPIN bundles, isolated from the active split."""

import hashlib
import io
import json
import re
import stat
import subprocess
import sys
import wave
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from .local import BUCKET, LOCAL, PRIVATE, init, read, stage

DEST = "GPU_POC/streaming-tts/incoming/syspin-hi-f/next-10h/"
META = ["metadata.csv", "transcripts.json"]


@contextmanager
def source(path):
    if path.is_dir():

        def fetch(name):
            p = path / name
            if p.is_symlink() or p.parent.is_symlink() or not p.is_file() or p.stat().st_size > 64 * 1024**2:
                raise ValueError("Missing or unexpected SYSPIN file")
            return p.read_bytes()

        yield fetch
        return
    with zipfile.ZipFile(path) as z:
        entries = {}
        for i in z.infolist():
            p = PurePosixPath(i.filename)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "\\" in i.filename
                or stat.S_ISLNK(i.external_attr >> 16)
                or p in entries
            ):
                raise ValueError("Unsafe or duplicate ZIP entry")
            if any(part in ("__MACOSX", "test_eval", "eval", "test") for part in p.parts):
                continue
            entries[p] = i
        roots = [
            p.parent for p in entries if p.name == "transcripts.json" and p.parent / "metadata.csv" in entries
        ]
        if len(roots) != 1:
            raise ValueError("Select one SYSPIN dataset with metadata.csv and transcripts.json")

        def fetch(name):
            i = entries[roots[0] / name]
            if i.file_size > 64 * 1024**2:
                raise ValueError("Unexpected file size")
            return z.read(i)

        yield fetch


def index(fetch):
    idx = {}

    def record(f):
        b = fetch(f)
        idx[f] = hashlib.sha256(b).hexdigest()
        return b

    meta = record(META[0]).decode("utf-8-sig").splitlines()
    labels = json.loads(record(META[1]))
    for row in meta:
        filename, _, speaker, style = row.split("|")
        if (
            not re.fullmatch(r"wavs/[a-zA-Z0-9_-]+\.wav", filename)
            or filename in idx
            or speaker != "syspin_hi_f_spk001"
            or style != "neutral"
        ):
            raise ValueError("Unexpected file, voice, style or duplicate in metadata")
        if not labels[Path(filename).stem]["transcript"].strip():
            raise ValueError("Missing transcript")
        with wave.open(io.BytesIO(record(filename))) as f:
            if f.getnchannels() != 1 or f.getframerate() != 48000 or not f.getnframes():
                raise ValueError("Expected mono 48 kHz recordings")
    if not meta or {Path(f).stem for f in list(idx)[2:]} != set(labels):
        raise ValueError("The recording list and transcripts disagree")
    return idx


def send(fetch, idx, bucket, upload=stage):
    batch = hashlib.sha256(json.dumps(idx, sort_keys=True).encode()).hexdigest()[:24]

    def push(title, entries):
        name = batch + "/" + title
        info = upload(bucket, name, entries, destination=DEST)
        (LOCAL / (name.replace("/", "-") + ".enc")).unlink(missing_ok=True)
        return info

    def files(names):
        for name in names:
            b = fetch(name)
            if hashlib.sha256(b).hexdigest() != idx[name]:
                raise ValueError("Source changed during upload")
            yield "incoming/" + batch + "/" + name, b

    names = sorted(idx)
    parts = [push(f"part-{i//150:04d}", files(names[i : i + 150])) for i in range(0, len(names), 150)]
    manifest = json.dumps(dict(sha256=idx, parts=parts, clips=len(idx) - 2)).encode()
    return push("READY", [("incoming/" + batch + "/manifest.json", manifest)])


def main():
    if not (PRIVATE / "e4.key").is_file():
        raise RuntimeError("The local encryption key is unavailable")
    target = read(LOCAL / "inbox.json")
    if target["bucket"] != BUCKET or target["prefix"] != DEST or not target["encrypted_only"]:
        raise ValueError("Destination mismatch")
    if len(sys.argv) == 1:
        choice = subprocess.run(
            [
                "osascript",
                "-e",
                'POSIX path of (choose file with prompt "Choose the next SYSPIN ZIP for encrypted upload" of type {"zip"})',
            ],
            capture_output=True,
            text=True,
        )
        if choice.returncode:
            return
        path = Path(choice.stdout.strip())
    else:
        path = Path(sys.argv[1]).expanduser()
    with source(path) as fetch:
        print("Checking the selected files locally…", flush=True)
        idx = index(fetch)
        print("Validated", len(idx) - 2, "clips. Encrypting before upload.", flush=True)
        send(fetch, idx, init())
        print("Encrypted upload verified. Keep the source and local encryption key.")


if __name__ == "__main__":
    main()
