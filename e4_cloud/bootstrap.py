"""RunPod entry point. Only the verified encrypted job bundle supplies executable code."""

import base64
import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import urllib.request

os.umask(0o077)
root = pathlib.Path("/workspace/e4")
root.mkdir(parents=True, exist_ok=True)
os.chdir(root)
key = base64.b64decode(os.environ.pop("E4_KEY"))
url = os.environ.pop("E4_BUNDLE")


def fetch():
    with urllib.request.urlopen(url, timeout=60) as f:
        return f.read()


def main():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "cryptography>=43"], check=True, timeout=100
        )
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    raw = fetch()
    assert hashlib.sha256(raw).hexdigest() == os.environ.pop("E4_SHA")
    clear = AESGCM(key).decrypt(raw[:12], raw[12:], b"input/job")
    with tarfile.open(fileobj=io.BytesIO(clear)) as ar:
        for o in ar:
            p = pathlib.Path(o.name)
            assert o.isfile() and not p.is_absolute() and ".." not in p.parts
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(ar.extractfile(o).read())
    path = root / "private.json"
    cfg = json.loads(path.read_text())
    path.unlink()
    cfg.update(key=base64.b64encode(key).decode())
    os.environ["PYTHONPATH"] = str(root) + ":" + str(root / "src")
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "e4_cloud.worker"],
        input=json.dumps(cfg).encode(),
    )
    # An operator will release the paid allocation once final results are checked.
    if proc.returncode == 0:
        while True:
            time.sleep(60)
    return proc.returncode


try:
    rc = main()
except BaseException as e:
    print("E4 bootstrap ended", type(e).__name__, flush=True)
    rc = 1
sys.exit(rc)
