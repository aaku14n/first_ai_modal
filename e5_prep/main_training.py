"""Cloud-only E5-main. Training, checkpoint uploads, and scoring use separate execution paths."""

import base64
import io
import json
import os
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest

RUN = Path("artifacts/clean-tts/wiki-depth/e5/e5-main")
DATA = Path("artifacts/syspin-e5/fresh")


def assess(ckpt, folder, *, panel_only=False):
    from e5_prep.main_asr import score_cuda
    from flat_rasa.e5_gate import configure
    from flat_rasa.e5_stream_eval import render

    configure(DATA)
    render(ckpt, folder, "cuda", extended=True, panel_only=panel_only)
    score_cuda(folder)
    rows = json.loads((folder / "scores.json").read_bytes())
    assert {r["mode"] for r in rows} == {"TF", "REF", "O-greedy", "stream-full", "stream-60ms"} and all(
        r["clips"] == 15 for r in rows
    )


def worker(cfg):
    cipher = AESGCM(base64.b64decode(cfg["key"]))
    verified = {}
    reports = {}
    failed = {}
    tasks = {}
    queued = {}
    stage = "setup"

    def put(name, raw, verify=True):
        nonce = os.urandom(12)
        blob = nonce + cipher.encrypt(nonce, raw, name.encode())
        req = urllib.request.Request(
            cfg["urls"][name][0], blob, {"Content-Type": "application/octet-stream"}, method="PUT"
        )
        with urllib.request.urlopen(req, timeout=180 if verify else 8) as r:
            assert 200 <= r.status < 300
        if verify:
            import hashlib

            with urllib.request.urlopen(cfg["urls"][name][1], timeout=180) as r:
                back = r.read()
            assert cipher.decrypt(back[:12], back[12:], name.encode()) == raw
            return hashlib.sha256(raw).hexdigest()

    def notify(phase):
        obj = dict(
            stage=phase,
            source=cfg["source"],
            stamp=time.time(),
            saved=verified,
            reports=reports,
            failed=failed,
        )
        for name in ("status", "info"):
            file = RUN / (name + ".json")
            if file.exists():
                obj[name] = json.loads(file.read_bytes())
        if phase in ("error", "complete"):
            obj["log"] = Path("trainer.log").read_text(errors="replace")[-32000:]
        put("progress", json.dumps(obj, allow_nan=False).encode(), False)

    def progress(phase):
        try:
            notify(phase)
        except Exception:
            pass

    def score_checkpoint(label, path):
        ready.result()
        f = RUN / "speech" / label
        with open("eval-" + label + ".log", "w") as log:
            subprocess.run(
                [sys.executable, "-u", "-m", "e5_prep.main_training", "score", str(path), str(f)],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for file in f.rglob("*"):
                if file.is_file() and file.suffix in {".csv", ".json", ".wav"}:
                    z.write(file, file.relative_to(f))
        for _ in range(4):
            try:
                return put("speech-" + label, buf.getvalue())
            except Exception:
                time.sleep(3)
        raise ValueError("Panel upload")

    def backup(path):
        return put(path.name, path.read_bytes())

    log = Path("trainer.log")
    log.touch()
    try:
        if not all(digest(Path(k)) == v for k, v in cfg["files"].items()):
            raise ValueError("Changed input")
        progress("dependencies")
        with log.open("w") as h:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-input",
                    "-q",
                    "soundfile",
                    "moshi==0.2.13",
                    "huggingface-hub==0.36.0",
                    "faster-whisper==1.1.1",
                    "ctranslate2==4.6.0",
                    "espeakng-loader==0.2.4",
                    "pillow",
                    "numpy<2.3",
                ],
                check=True,
                stdout=h,
                stderr=subprocess.STDOUT,
                timeout=600,
            )
            progress("preflight")
            from e5_prep.main_checks import download

            # The optimizer only uses the verified codes. Load speech assets
            # concurrently and wait for them in the separate scoring thread.
            asset_pool = ThreadPoolExecutor(1)
            ready = asset_pool.submit(download, cfg["assets"], base64.b64decode(cfg.pop("audio_key")))
            # Supply the same 15 validation references in the layout consumed by Whisper.
            from flat_rasa.e4_whisper import OUT

            refs = OUT / "validation"
            refs.mkdir(exist_ok=True, parents=True)
            panel_ids = json.loads((DATA / "panel-ids.json").read_bytes())
            rows = json.loads((DATA / "source.json").read_bytes())["rows"]
            labels = [
                dict(clip_id=r["clip_id"], text=r["text"])
                for r in rows
                if r["split"] == "validation" and r["clip_id"] in panel_ids
            ]
            assert len(labels) == len(set(panel_ids)) == 15
            (refs / "panel-ids.json").write_text(json.dumps(panel_ids))
            (refs / "e3-validation.json").write_text(json.dumps(labels))
            del rows
            progress("preflight")
            subprocess.run(
                [sys.executable, "-m", "flat_rasa.e5_preflight", "e5-main"],
                stdout=h,
                stderr=subprocess.STDOUT,
                check=True,
            )
            put("preflight", (DATA / "e5-main-preflight.json").read_bytes())
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "flat_rasa.train_e5", "--arm", "e5-main", "--train"],
                stdout=h,
                stderr=subprocess.STDOUT,
            )
            with ThreadPoolExecutor(2) as uploads, ThreadPoolExecutor(1) as scores:
                while True:
                    code = proc.poll()
                    for p in list(tasks):
                        if tasks[p].done():
                            fut = tasks.pop(p)
                            if not fut.exception():
                                verified[p.name] = fut.result()
                    paths = sorted(RUN.glob("round-*.pt"))
                    for p in paths:
                        if p.name not in verified and p not in tasks:
                            tasks[p] = uploads.submit(backup, p)
                        n = int(p.stem.split("-")[-1])
                        if n % 5 == 0 and str(n) not in queued:
                            queued[str(n)] = scores.submit(score_checkpoint, str(n), p)
                    if code == 0 and "best" not in queued:
                        queued["best"] = scores.submit(score_checkpoint, "best", RUN / "best.pt")
                    for label, fut in queued.items():
                        if fut.done():
                            if fut.exception():
                                failed[label] = type(fut.exception()).__name__
                            else:
                                reports[label] = fut.result()
                    if code is not None and not tasks and all(f.done() for f in queued.values()):
                        if code != 0 or not paths:
                            raise RuntimeError("Training failed")
                        break
                    progress("training" if code is None else "saving")
                    time.sleep(6)
        stage = "restore"
        import torch

        from flat_rasa.e5_gate import configure
        from flat_rasa.e5_model import StreamingModel
        from flat_rasa.train_e5 import load_checkpoint

        configure(DATA)
        for alias in ("best", "best-book1", "latest"):
            file = RUN / (alias + ".pt")
            ckpt = load_checkpoint(file)
            assert verified[f"round-{ckpt['epoch']:02d}.pt"] == digest(file)
            model = StreamingModel(len(ckpt["vocab"]), "e5-main")
            model.load_state_dict(ckpt["model"])
            opt = torch.optim.AdamW(model.parameters())
            opt.load_state_dict(ckpt["optimizer"])
            assert opt.state and ckpt["step"] == 727 * ckpt["epoch"]
        stage = "complete"
    except Exception as e:
        with log.open("a") as h:
            print(
                "failure",
                stage,
                type(e).__name__,
                [(Path(f.filename).name, f.lineno) for f in traceback.extract_tb(e.__traceback__)],
                file=h,
            )
        stage = "error"
    for _ in range(12):
        try:
            notify(stage)
            return
        except Exception:
            time.sleep(5)
    raise RuntimeError("Could not publish status")


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) == 4 and sys.argv[1] == "score":
        assess(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        worker(json.load(sys.stdin))
