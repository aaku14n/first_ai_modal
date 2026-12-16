"""No cloud-account credentials. Only short-lived links for this single job."""

import base64
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .store import digest, pack, unpack

D = Path("artifacts/syspin-hi-f-10h-e4/combined")
TRAIN = Path("artifacts/clean-tts/wiki-depth/e4")


def read(p):
    return json.loads(p.read_text())


def run(command, log, timeout=800):
    with Path(log).open("ab") as f:
        subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=timeout)


class Worker:
    def __init__(self, cfg):
        self.key = base64.b64decode(cfg["key"])
        self.cfg = cfg
        self.progress = {"stage": "starting"}
        self.event = threading.Event()
        self.queue = ThreadPoolExecutor(max_workers=2)
        self.jobs = []
        self.saved_rounds = set()

    def upload(self, name, src):
        for i in range(4):
            try:
                with src.open("rb") as b:
                    resp = requests.put(
                        self.cfg["puts"][name],
                        data=b,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=(12, 150),
                    )
                    resp.raise_for_status()
                return
            except requests.RequestException:
                if i == 3:
                    raise
                time.sleep(2**i)

    def archive(self, name, files):
        path = Path(name.replace("/", "-") + ".enc")
        pack(path, name, self.key, files)
        self.upload(name, path)
        if name.startswith("training/round-"):
            self.saved_rounds.add(int(name.split("-")[-1]))
            self.progress["uploaded_rounds"] = sorted(self.saved_rounds)
        path.unlink()

    def send(self, name, files):
        result = self.queue.submit(self.archive, name, list(files))
        self.jobs.append(result)
        return result

    def status(self):
        nonce = os.urandom(12)
        item = dict(self.progress, stamp=time.time())
        for key, path in [("whisper", D / "whisper-progress.json"), ("training", TRAIN / "status.json")]:
            if path.exists():
                val = read(path)
                if key == "training":
                    val["rounds"] = val.get("rounds", [])
                item[key] = val
        for key, name in [("encoding", "encoding.json"), ("temporary", "trial-batch16/status.json")]:
            path = D / "batch1" / name
            if path.is_file():
                item[key] = read(path)
        if Path("align.log").exists():
            latest = [
                t
                for t in Path("align.log").read_text(errors="replace").splitlines()
                if t.startswith("Alignment pass ")
            ]
            if latest:
                item["pass"] = int(latest[-1].split()[2])
        if Path("timing.log").is_file():
            counts = [
                line.split()[1]
                for line in Path("timing.log").read_text(errors="replace").splitlines()
                if line.startswith("Audited ")
            ]
            if counts:
                item["audited"] = int(counts[-1])
        p = Path("pulse.enc")
        p.write_bytes(nonce + AESGCM(self.key).encrypt(nonce, json.dumps(item).encode(), b"progress"))
        self.upload("progress", p)

    def pulse(self):
        while not self.event.is_set():
            try:
                self.status()
            except Exception:
                pass
            self.event.wait(20)

    def fetch(self, kind):
        rec = self.cfg["gets"][kind]
        f = Path(kind.replace("/", "-") + ".enc")
        for i in range(3):
            try:
                with requests.get(rec["url"], stream=True, timeout=(12, 100)) as resp, f.open("wb") as out:
                    resp.raise_for_status()
                    for chunk in resp.iter_content(4 * 1024 * 1024):
                        out.write(chunk)
                assert digest(f) == rec["sha256"]
                break
            except Exception:
                if i == 2:
                    raise
        unpack(f, Path.cwd(), kind, self.key)
        f.unlink()

    def start(self):
        import torch

        for file, expected in self.cfg["hashes"].items():
            if digest(Path(file)) != expected:
                raise ValueError("Code checksum mismatch")
        self.progress.update(
            verified_modules=len(self.cfg["hashes"]), trainer_sha=self.cfg["hashes"]["flat_rasa/train_e4.py"]
        )
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        self.progress.update(
            stage="loading encrypted media", gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)
        )
        with ThreadPoolExecutor(max_workers=3) as pool:
            tasks = [pool.submit(self.fetch, k) for k in self.cfg["gets"]]
            run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-input",
                    "-q",
                    "soundfile",
                    "faster-whisper==1.1.1",
                    "ctranslate2==4.6.0",
                    "huggingface-hub==0.36.0",
                    "pillow",
                    "pytest",
                    "numpy<2.3",
                ],
                "install.log",
                300,
            )
            for t in tasks:
                t.result()
        if self.cfg["phase"] == "prep":
            self.prepare()
        else:
            run(
                [sys.executable, "-m", "pip", "install", "--no-input", "-q", "moshi==0.2.13"],
                "install.log",
                600,
            )
            from .training import train

            train(self)

    def transcribe(self):
        try:
            run([sys.executable, "-u", "-m", "e4_cloud.speech"], "speech.log", None)
        except Exception as e:
            self.progress["speech_error"] = type(e).__name__
            raise
        finally:
            files = [
                D / "whisper-results.csv",
                D / "whisper-progress.json",
                D / "whisper-10pct.json",
                *(D / "whisper").glob("*.json"),
            ]
            files.extend(p for p in (D / "e3-comparison").iterdir() if p.suffix in (".csv", ".json"))
            self.send(
                "processed/whisper",
                [(p, p) for p in files if p.is_file()] + [(D / "speech.log", Path("speech.log"))],
            )
        self.progress["speech_complete"] = True

    def prepare(self):
        self.progress["stage"] = "unit checks"
        run([sys.executable, "-m", "pytest", "-q", "flat_rasa/test_e4.py"], "unit.log", 150)
        if "processed/timing" in self.cfg["gets"]:
            assert len(read(D / "timing-summary.json")["metrics"]) == 5014
            assert len(read(D / "sentence-ctc.json")["history"]) == 30
            for log in ["align.log", "timing.log"]:
                Path(log).write_bytes((D / log).read_bytes())
            self.progress.update(stage="Hindi Whisper · verified timing restored", aligned=5014, audited=5014)
            self.transcribe()
        else:
            self.progress["stage"] = "Hindi Whisper and CTC"
            with ThreadPoolExecutor(max_workers=2) as pool:
                wav = pool.submit(self.transcribe)
                run([sys.executable, "-u", "-m", "flat_rasa.e4_expand", "align"], "align.log", None)
                self.progress["aligned"] = 5014
                self.progress["stage"] = "auditing acoustic timing"
                run([sys.executable, "-u", "-m", "flat_rasa.e4_quality", "timing"], "timing.log", None)
                files = [
                    D / p
                    for p in [
                        "aligner.pt",
                        "sentence-ctc.json",
                        "phone-timing.csv",
                        "timing-summary.json",
                        "timing-checks.csv",
                        "map-ids.json",
                        "review-maps.npz",
                        "cache-check.json",
                    ]
                ]
                self.send(
                    "processed/timing",
                    [(p, p) for p in files]
                    + [(D / log, Path(log)) for log in ["align.log", "timing.log", "unit.log"]],
                )
                self.progress.update(stage="waiting for Hindi audit", audited=5014)
                wav.result()
        run([sys.executable, "-u", "-m", "flat_rasa.e4_quality", "report"], "gate.log", 90)
        gate = read(D / "gate.json")
        self.progress.update(
            stage="publishing checks", checks=gate["checks"], eligible=gate["training_count"]
        )
        files = [
            D / p
            for p in [
                "gate.json",
                "aligner.pt",
                "sentence-ctc.json",
                "filtered-split.json",
                "phone-timing.csv",
                "timing-summary.json",
                "timing-checks.csv",
                "review.csv",
                "map-ids.json",
                "review-maps.npz",
                "whisper-10pct.json",
                "whisper-results.csv",
                "whisper-progress.json",
                "cache-check.json",
            ]
        ]
        files.extend(p for p in (D / "e3-comparison").iterdir() if p.suffix in (".csv", ".json"))
        files.extend((D / "whisper").glob("*.json"))
        entries = [(p, p) for p in files] + [
            (D / log, Path(log)) for log in ["unit.log", "align.log", "speech.log", "timing.log", "gate.log"]
        ]
        self.send("processed/data", entries)
        self.progress["outcome"] = (
            "ready for review" if gate["automatic_checks_pass"] else "blocked by data checks"
        )

    def main(self):
        t = threading.Thread(target=self.pulse, daemon=True)
        t.start()
        rc = 1
        try:
            self.start()
            for j in self.jobs:
                j.result()
            self.progress["stage"] = "complete"
            rc = 0
        except BaseException as exc:
            self.progress.update(stage="error", error=type(exc).__name__)
            Path("failure.log").write_text(traceback.format_exc())
            try:
                self.archive("diagnostic", [(p, p) for p in Path(".").glob("*.log")])
            except Exception:
                pass
        finally:
            self.event.set()
            self.queue.shutdown(wait=True)
            t.join()
            self.status()
        return rc


if __name__ == "__main__":
    sys.exit(Worker(json.load(sys.stdin)).main())
