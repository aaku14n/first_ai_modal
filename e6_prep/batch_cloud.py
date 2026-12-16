"""Unpack verified cloud sections, write one protected candidate bundle per recording."""

import base64
import hashlib
import io
import json
import os
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def sha(b):
    return hashlib.sha256(b).hexdigest()


def enc(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def seal(key, name, data):
    nonce = os.urandom(12)
    return nonce + key.encrypt(nonce, data, name.encode())


def clear(key, name, data):
    return key.decrypt(data[:12], data[12:], name.encode())


local = threading.local()


def transfer(url, data=None, create=False):
    if not hasattr(local, "http"):
        local.http = requests.Session()
    for attempt in range(5):
        try:
            if data is None:
                r = local.http.get(url, timeout=(10, 90))
            else:
                h = {"Content-Type": "application/octet-stream"}
                if create:
                    h["x-goog-if-generation-match"] = "0"
                r = local.http.put(url, headers=h, data=data, timeout=(10, 90))
                if create and r.status_code == 412:
                    return
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def bundle(r, d, a, c):
    k = r["clip_id"]
    if (
        not d["name"].endswith("/" + sha(k.encode()) + ".pending")
        or r["split"] != "train"
        or not r["cleared"]
        or r["speaker"] != d["label"]
        or r["source_sha256"] != d["source"]
        or r["audio_sha256"] != sha(a)
        or sha(a) != d["audio"]
        or r["samples"] != d["samples"]
        or not a.startswith(b"fLaC")
        or r.get("flags")
        or r.get("timing_hold")
        or not r.get("phonemes")
        or not r.get("ctc_ends_samples")
        or r["ctc_ends_samples"][-1] != r["samples"]
        or not r.get("text_punct")
        or r["lead_ms"] not in (50, 60)
        or r["trail_ms"] not in (50, 60)
        or r["peak_db"] > -1
    ):
        raise ValueError("clip metadata")
    codes = np.load(io.BytesIO(c), allow_pickle=False)
    if (
        codes.shape != ((r["samples"] + 1919) // 1920, 8)
        or codes.dtype.kind not in "iu"
        or codes.min() < 0
        or codes.max() >= 2048
        or r["code_sha256"] != d["codes"]
        or sha(codes.astype("<i2").tobytes()) != d["codes"]
    ):
        raise ValueError("codes")
    r.update(
        speaker_id="spk_minor",
        speaker_route="shared",
        source_speaker_label=d["label"],
        training_slot=10,
        shared_pool_approved=True,
        identity_flags=d["identity"],
        voice_receipt=d["voice"],
        pool_decision=d["decision"],
        speakers_detected=1,
        overlap=False,
        overlap_s=0,
        speech_s=d["speech"],
        origin="scraped-hi",
        sentence_type="unknown",
        batch=d["batch"],
        training_ready=False,
        status="pending_release",
        sample_rate=24000,
        flags=[],
        audit_passed=d["audited"],
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, val in [("recording.flac", a), ("mimi8.npy", c), ("transcript.json", enc(r))]:
            z.writestr(zipfile.ZipInfo(name), val)
    return buf.getvalue()


def run(cfg):
    key = AESGCM(base64.b64decode(cfg["key"]))
    inp = AESGCM(base64.b64decode(os.environ.pop("INPUT_KEY")))
    verified = {}

    def report(phase, **extra):
        data = enc(dict(phase=phase, count=len(verified), time=time.time(), **extra))
        transfer(cfg["status"], seal(key, "status", data))

    def read_section(n):
        s = cfg["sections"][n]
        b = clear(inp, n, transfer(s["url"]))
        if sha(b) != s["sha"]:
            raise ValueError("input digest")
        return b

    def push(k, d, buf):
        encrypted = seal(key, d["name"], buf)
        transfer(d["put"], encrypted, True)
        check = transfer(d["read"])
        if clear(key, d["name"], check) != buf:
            raise ValueError("readback")
        return k, dict(
            sha256=sha(buf), size=len(check), md5=base64.b64encode(hashlib.md5(check).digest()).decode()
        )

    try:
        report("packing")
        sections = sorted(cfg["sections"])
        with ThreadPoolExecutor(4) as preload, ThreadPoolExecutor(24) as uploads:
            pending = {s: preload.submit(read_section, s) for s in sections[:4]}
            work = []
            for i, n in enumerate(sections):
                if i + 4 < len(sections):
                    name = sections[i + 4]
                    pending[name] = preload.submit(read_section, name)
                with zipfile.ZipFile(io.BytesIO(pending.pop(n).result())) as z:
                    rows = json.loads(z.read("pending.json"))
                    idx = {r["clip_id"]: r for r in rows}
                    if len(idx) != len(rows):
                        raise ValueError("duplicate inputs")
                    for k, d in cfg["sections"][n]["rows"].items():
                        buf = bundle(idx[k], d, z.read("audio/" + k + ".flac"), z.read("codes/" + k + ".npy"))
                        work.append(uploads.submit(push, k, d, buf))
                        if len(work) >= 64:
                            k2, item = work.pop(0).result()
                            verified[k2] = item
                            if len(verified) % 200 == 0 or len(verified) == 1:
                                report("uploading")
            for task in work:
                k2, item = task.result()
                verified[k2] = item
        if len(verified) != cfg["count"]:
            raise ValueError("coverage")
        result = enc(verified)
        transfer(cfg["results"], seal(key, "results", result))
        if clear(key, "results", transfer(cfg["check"])) != result:
            raise ValueError("results receipt")
        report("complete", sha256=sha(result))
    except Exception as exc:
        import traceback

        report(
            "failed",
            error=type(exc).__name__,
            lines=[
                f.lineno
                for f in traceback.extract_tb(exc.__traceback__)
                if f.filename.endswith("batch_cloud.py")
            ],
            http=getattr(getattr(exc, "response", None), "status_code", None),
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    run(json.load(sys.stdin))
