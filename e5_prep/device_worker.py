"""Run only the E5 architecture checks on the requested RunPod device."""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest


def main():
    cfg = json.load(sys.stdin)
    cipher = AESGCM(base64.b64decode(cfg["key"]))

    def notify(**status):
        raw = json.dumps(status, allow_nan=False).encode()
        nonce = os.urandom(12)
        data = nonce + cipher.encrypt(nonce, raw, b"e5-device")
        for i in range(4):
            try:
                req = urllib.request.Request(
                    cfg["result"], data, {"Content-Type": "application/octet-stream"}, method="PUT"
                )
                with urllib.request.urlopen(req, timeout=30):
                    return
            except Exception:
                if i == 3:
                    raise
                time.sleep(2**i)

    try:
        if any(digest(Path(p)) != h for p, h in cfg["files"].items()):
            raise ValueError("Digest mismatch")
        notify(stage="dependencies")
        with open("setup.log", "wb") as f:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-input",
                    "soundfile",
                    "moshi==0.2.13",
                    "huggingface-hub==0.36.0",
                    "pillow",
                    *(["faster-whisper==1.1.1", "ctranslate2==4.6.0"] if cfg.get("main_checks") else []),
                    *(["espeakng-loader==0.2.4"] if cfg.get("rescore") else []),
                    "numpy<2.3",
                ],
                stdout=f,
                stderr=f,
                check=True,
                timeout=600,
            )
        if cfg.get("rescore"):
            from e5_prep.rescore_worker import check
        elif cfg.get("main_checks"):
            from e5_prep.main_checks import check
        elif cfg.get("audible"):
            from flat_rasa.e5_audible import check
        else:
            from flat_rasa.e5_latency import check

        check(json.loads(Path("probe.json").read_bytes()), notify)
    except Exception as exc:
        import traceback

        err = traceback.extract_tb(exc.__traceback__)[-1]
        notify(
            stage="error",
            error=type(exc).__name__,
            detail=str(exc)[-900:] if isinstance(exc, RuntimeError) else "",
            file=Path(err.filename).name,
            line=err.lineno,
        )
        raise


if __name__ == "__main__":
    main()
