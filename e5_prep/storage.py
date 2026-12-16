"""Generation-pinned reads and create-only, authenticated E5 objects."""

import hashlib
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def encode(obj):
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def folder(url):
    parsed = urlsplit(url)
    path = unquote(parsed.path).strip("/")
    if parsed.scheme == "gs":
        bucket = parsed.netloc
    elif parsed.scheme == "https" and parsed.hostname in (
        "console.cloud.google.com",
        "storage.cloud.google.com",
        "storage.googleapis.com",
    ):
        path = path.removeprefix("storage/browser/")
        bucket, _, path = path.partition("/")
    elif not parsed.scheme:
        bucket, _, path = path.partition("/")
    else:
        raise ValueError("Use a Google Cloud Storage folder")
    if not bucket or not path or any(x in ("", ".", "..") for x in path.split("/")) or "@" in bucket:
        raise ValueError("A bucket and a specific prefix are required")
    return bucket, path + "/"


class GCS:
    def __init__(self):
        from google.cloud import storage

        self.client = storage.Client()

    def list(self, url):
        bucket, prefix = folder(url)
        for b in self.client.list_blobs(bucket, prefix=prefix):
            yield dict(bucket=bucket, name=b.name, generation=int(b.generation), size=b.size, md5=b.md5_hash)

    def info(self, bucket, name):
        b = self.client.bucket(bucket).get_blob(name)
        return (
            None
            if b is None
            else dict(bucket=bucket, name=name, generation=int(b.generation), size=b.size, md5=b.md5_hash)
        )

    def get(self, ref):
        from google.cloud.storage.retry import DEFAULT_RETRY

        blob = self.client.bucket(ref["bucket"]).blob(ref["name"], generation=ref["generation"])
        raw = blob.download_as_bytes(
            if_generation_match=ref["generation"], checksum="crc32c", retry=DEFAULT_RETRY.with_deadline(150)
        )
        if len(raw) != ref["size"]:
            raise OSError("Incomplete download")
        return raw

    def create(self, bucket, name, data):
        blob = self.client.bucket(bucket).blob(name, chunk_size=8 * 1024 * 1024)
        blob.upload_from_string(
            data,
            content_type="application/octet-stream",
            checksum="crc32c",
            if_generation_match=0,
            timeout=180,
        )


class Vault:
    def __init__(self, store, dest, key):
        self.store = store
        self.bucket, self.prefix = folder(dest)
        if len(key) != 32:
            raise ValueError("Expected a 32-byte key")
        self.cipher = AESGCM(key)

    def info(self, name):
        return self.store.info(self.bucket, self.prefix + name + ".enc")

    def get(self, name, ref=None):
        ref = ref or self.info(name)
        if not ref:
            raise FileNotFoundError(name)
        raw = self.store.get(ref)
        return self.cipher.decrypt(raw[:12], raw[12:], (self.prefix + name).encode())

    def read(self, name):
        return json.loads(self.get(name))

    def put(self, name, data):
        ref = self.info(name)
        if ref is None:
            nonce = os.urandom(12)
            raw = nonce + self.cipher.encrypt(nonce, data, (self.prefix + name).encode())
            self.store.create(self.bucket, self.prefix + name + ".enc", raw)
            ref = self.info(name)
        if not ref or sha(self.get(name, ref)) != sha(data):
            raise OSError("Existing or uploaded object failed verification: " + name)
        return dict(name=name, sha256=sha(data), generation=ref["generation"])

    def save(self, name, obj):
        return self.put(name, encode(obj))

    def checked(self, obj):
        r = self.info(obj["name"])
        if not r or r["generation"] != obj["generation"]:
            raise OSError("Missing or replaced object")
        data = self.get(obj["name"], r)
        if sha(data) != obj["sha256"]:
            raise OSError("Digest mismatch")
        return data


def secret(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_mode & 0o077:
        raise ValueError("Use a private key file with mode 0600")
    return p.read_bytes()
