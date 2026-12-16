"""Authenticated encrypted bundles. Keep project credentials entirely on the Mac."""

import hashlib
import io
import os
import tarfile
from pathlib import Path

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack(dest, name, key, entries):
    nonce = os.urandom(12)
    enc = Cipher(algorithms.AES(key), modes.GCM(nonce)).encryptor()
    enc.authenticate_additional_data(name.encode())
    with dest.open("wb") as f:
        f.write(nonce)

        class Sink:
            def write(self, b):
                f.write(enc.update(b))
                return len(b)

        seen = set()
        with tarfile.open(fileobj=Sink(), mode="w|") as t:
            for path, data in entries:
                path = str(path)
                assert path not in seen and not path.startswith("/") and ".." not in Path(path).parts
                seen.add(path)
                data = data.read_bytes() if isinstance(data, Path) else data
                item = tarfile.TarInfo(path)
                item.size = len(data)
                item.mode = 0o600
                t.addfile(item, io.BytesIO(data))
        f.write(enc.finalize())
        f.write(enc.tag)
    return len(seen)


def unpack(src, root, name, key):
    root.mkdir(exist_ok=True, parents=True)
    with src.open("rb") as f:
        nonce = f.read(12)
        f.seek(-16, 2)
        tag = f.read()
        f.seek(12)
        dec = Cipher(algorithms.AES(key), modes.GCM(nonce, tag)).decryptor()
        dec.authenticate_additional_data(name.encode())
        import tempfile

        with tempfile.TemporaryFile(dir=root) as tmp:
            remaining = src.stat().st_size - 28
            while remaining:
                chunk = f.read(min(4 * 1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("Incomplete bundle")
                tmp.write(dec.update(chunk))
                remaining -= len(chunk)
            tmp.write(dec.finalize())
            tmp.seek(0)
            with tarfile.open(fileobj=tmp) as ar:
                for obj in ar:
                    if not obj.isfile() or obj.name.startswith("/") or ".." in Path(obj.name).parts:
                        raise ValueError("Unexpected member")
                    dest = root / obj.name
                    if not dest.resolve().is_relative_to(root.resolve()):
                        raise ValueError("Invalid path")
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with ar.extractfile(obj) as a, dest.open("wb") as b:
                        import shutil

                        shutil.copyfileobj(a, b)
