"""A40 preparation only. Signed input generations and encrypted section outputs."""

import base64
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, unpack

from .storage import encode


def retry(fn):
    for i in range(5):
        try:
            return fn()
        except requests.RequestException:
            if i == 4:
                raise
            time.sleep(2**i)


class Job:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cipher = AESGCM(base64.b64decode(cfg["key"]))
        self.status = {"stage": "bootstrap", "done": 0, "whisper": 0, "checks": 0, "verified": 0}
        self.finished = threading.Event()
        self.connections = threading.local()

    def put(self, name, data):
        nonce = os.urandom(12)
        buf = nonce + self.cipher.encrypt(nonce, data, name.encode())

        def send():
            r = requests.put(
                self.cfg["puts"][name],
                headers={"Content-Type": "application/octet-stream"},
                data=buf,
                timeout=(12, 200),
            )
            r.raise_for_status()

        retry(send)

    def poll(self):
        while not self.finished.is_set():
            try:
                self.put("progress", encode(dict(self.status, stamp=time.time())))
            except Exception:
                pass
            self.finished.wait(12)

    def get(self, ref):
        if not hasattr(self.connections, "session"):
            self.connections.session = requests.Session()

        def fetch():
            r = self.connections.session.get(self.cfg["urls"][ref["name"]], timeout=(15, 90))
            r.raise_for_status()
            return r.content

        data = retry(fetch)
        if len(data) != ref["size"] or base64.b64encode(hashlib.md5(data).digest()).decode() != ref["md5"]:
            raise ValueError("Source mismatch")
        return data

    def assets(self):
        def download():
            with requests.get(self.cfg["models"], stream=True, timeout=(15, 240)) as res:
                res.raise_for_status()
                with open("models.enc", "wb") as f:
                    for chunk in res.iter_content(4194304):
                        f.write(chunk)

        retry(download)
        if digest(Path("models.enc")) != self.cfg["digest"]:
            raise ValueError("Asset mismatch")
        unpack(Path("models.enc"), Path("."), "models", base64.b64decode(self.cfg["key"]))

    def emit(self, kind, section, metrics):
        self.status.update(section=section, in_section=metrics["processed"])

    def audit(self, asr, k, row, data):
        from flat_rasa.e2_score import errors
        from flat_rasa.e4_whisper import speech_samples

        seg, _ = asr.transcribe(
            speech_samples(io.BytesIO(data)),
            language="hi",
            task="transcribe",
            beam_size=1,
            temperature=0,
            condition_on_previous_text=False,
            vad_filter=False,
            max_new_tokens=440,
            no_repeat_ngram_size=3,
            repetition_penalty=1.1,
            compression_ratio_threshold=2.4,
        )
        text = " ".join(t.text.strip() for t in seg).strip()
        a = errors(row["text"], text)
        self.status["whisper"] += 1
        return dict(
            clip_id=k,
            hypothesis=text,
            cer=100 * a["character_edits"] / a["characters"],
            wer=100 * a["word_edits"] / a["words"],
            **a,
        )

    def run(self):
        for p, h in self.cfg["hashes"].items():
            if digest(Path(p)) != h:
                raise ValueError("Code mismatch")
        self.status.update(stage="dependencies", verified_modules=len(self.cfg["hashes"]))
        with ThreadPoolExecutor(1) as pool:
            job = pool.submit(self.assets)
            with open("install.log", "wb") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--no-input",
                        "soundfile",
                        "moshi==0.2.13",
                        "faster-whisper==1.1.1",
                        "ctranslate2==4.6.0",
                        "huggingface-hub==0.36.0",
                        "pillow",
                        "pytest",
                        "numpy<2.3",
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    check=True,
                    timeout=700,
                )
            self.status.update(stage="loading models")
            job.result()
        import soundfile as sf
        import torch

        from e4_cloud.speech import model

        from .pipeline import codes, media, parts, process_section, remember
        from .process import Processor

        if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
            raise ValueError("Expected A40")
        torch.set_num_threads(3)
        self.status.update(gpu=torch.cuda.get_device_name())
        cfg = json.loads(Path("data.json").read_bytes())
        seen = {k: set(a) for k, a in cfg["seen"].items()}
        engine = Processor("cuda", Path("assets"), cfg)
        asr = model()
        rows = cfg["rows"]
        panel = set(random.Random(314159).sample(range(len(rows)), (len(rows) + 9) // 10))
        self.status.update(stage="preparing", total=len(rows), whisper_total=len(panel))

        class Store:
            def get(self, ref):
                return cache[ref["name"]]

        class Local:
            store = Store()

        accepted = reviewed = 0

        def push(name, content):
            self.put(name, content)
            self.status["verified"] += 1

        with ThreadPoolExecutor(10) as downloads, ThreadPoolExecutor(1) as uploads:
            last = None
            for number, (key, s) in enumerate(parts(len(rows)), 1):
                block = rows[s]
                name = f"section-{number:03d}"
                if name in self.cfg.get("reuse", {}):
                    for r in self.cfg["reuse"][name]["rows"]:
                        remember(seen, r)
                    accepted += len(self.cfg["reuse"][name]["rows"])
                    reviewed += len(block) - len(self.cfg["reuse"][name]["rows"])
                    self.status["done"] += len(block)
                    continue
                self.status.update(section=key, in_section=0, stage="fetching")
                cache = {}
                speech = []
                for row, data in zip(block, downloads.map(lambda r: self.get(r["ref"]), block), strict=True):
                    cache[row["ref"]["name"]] = data
                    self.status["checks"] += 1
                self.status.update(stage="audio and Hindi checks")
                for i, r in enumerate(block, s.start):
                    raw = cache[r["ref"]["name"]]
                    try:
                        info = sf.info(io.BytesIO(raw))
                        if not (
                            info.samplerate == 48000
                            and info.format == "WAV"
                            and info.channels == 1
                            and info.frames > 0
                        ):
                            r["flags"].append("invalid_audio")
                            continue
                    except sf.LibsndfileError:
                        r["flags"].append("invalid_audio")
                        continue
                    if i in panel:
                        speech.append(self.audit(asr, r["clip_id"], r, raw))
                self.status.update(stage="alignment and encoding")
                ok, held, audio, arrays = process_section(
                    Local(), engine, block, seen, cfg, downloads, self, key
                )
                if len(ok) + len(held) != len(block):
                    raise ValueError("Incomplete section")
                content = io.BytesIO()
                import zipfile

                with zipfile.ZipFile(content, "w") as z:
                    for label, payload in [
                        ("labels", encode(ok)),
                        ("review", encode(held)),
                        ("audio", media(audio)),
                        ("codes8", codes(arrays)),
                        ("speech", encode(speech)),
                    ]:
                        z.writestr(label, payload)
                if last:
                    last.result()
                last = uploads.submit(push, name, content.getvalue())
                accepted += len(ok)
                reviewed += len(held)
                self.status.update(done=accepted + reviewed, accepted=accepted, review=reviewed)
            if last:
                last.result()
        self.status.update(stage="complete")


def main():
    j = Job(json.load(sys.stdin))
    t = threading.Thread(target=j.poll, daemon=True)
    t.start()
    try:
        j.run()
    except Exception as e:
        j.status.update(
            stage="error",
            error=type(e).__name__,
            trace=[[Path(x.filename).name, x.lineno] for x in traceback.extract_tb(e.__traceback__)[-6:]],
        )
        if isinstance(e, ImportError):
            j.status["missing_module"] = getattr(e, "name", None)
        if Path("install.log").exists():
            j.put("diagnostic", Path("install.log").read_bytes()[-15000:])
    finally:
        j.finished.set()
        t.join(45)
        j.put("progress", encode(dict(j.status, stamp=time.time())))


if __name__ == "__main__":
    main()
