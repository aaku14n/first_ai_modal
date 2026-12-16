"""Preparation only. The A40 writes encrypted, independently recoverable sections."""

import os, sys, io, threading, time, subprocess, traceback, json, base64, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from e5_prep.gpu_worker import Job, retry
from e5_prep.storage import encode, sha
from e4_cloud.store import digest, unpack
import requests


def install(args, name):
    with open(name + ".log", "wb") as f:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-input", "-q"] + args,
            check=True,
            stdout=f,
            stderr=subprocess.STDOUT,
            timeout=1050,
        )


def resource(url, path, checksum):
    def download():
        with requests.get(url, stream=True, timeout=(15, 180)) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for block in r.iter_content(4194304):
                    f.write(block)

    retry(download)
    if digest(path) != checksum:
        raise ValueError("Model checksum mismatch")


def diarize(profile):
    from nemo.collections.asr.models import SortformerEncLabelModel

    d = profile["speaker_model"]
    path = Path(d["filename"])
    if not path.is_file() or digest(path) != d["sha256"]:
        resource(
            "https://huggingface.co/" + d["repo"] + "/resolve/" + d["revision"] + "/" + d["filename"],
            path,
            d["sha256"],
        )
    model = SortformerEncLabelModel.restore_from(restore_path=str(path), map_location="cuda")
    model.eval()
    for k, v in dict(chunk_len=340, chunk_right_context=40, fifo_len=40, spkcache_update_period=300).items():
        setattr(model.sortformer_modules, k, v)
    return model


class Runner(Job):
    def publish(self, name, body):
        self.put(name, body)

        def fetch():
            r = requests.get(self.cfg["reads"][name], timeout=(10, 180))
            r.raise_for_status()
            return r.content

        raw = retry(fetch)
        if self.cipher.decrypt(raw[:12], raw[12:], name.encode()) != body:
            raise ValueError("Cloud verification failed")
        self.status["backups"][name] = sha(body)

    def run(self):
        for name, h in self.cfg["hashes"].items():
            if digest(Path(name)) != h:
                raise RuntimeError("Package verification failed")
        cfg = json.load(open("data.json"))
        rows = cfg["rows"]
        c = cfg["profile"]
        if (
            not rows
            or c["batch"] != "scraped-hi"
            or any(
                r["split"] != "train" or not r["cleared"] or not r["license_ref"] or r["license"] == "unknown"
                for r in rows
            )
        ):
            raise ValueError("Membership")
        self.status.update(total=len(rows), stage="loading", backups={}, sampled=0, encoded=0)
        with ThreadPoolExecutor(3) as pool:
            assets = pool.submit(resource, self.cfg["models"], Path("models.enc"), self.cfg["digest"])
            install(
                [
                    "soundfile",
                    "moshi==0.2.13",
                    "faster-whisper==1.1.1",
                    "ctranslate2==4.6.0",
                    "huggingface-hub==0.36.0",
                    "pillow",
                    "pytest",
                    "numpy<2.3",
                    "espeakng-loader==0.2.4",
                ],
                "install",
            )
            assets.result()
            unpack(Path("models.enc"), Path("."), "models", base64.b64decode(os.environ.pop("E6_MODEL_KEY")))
        import torch

        if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
            raise RuntimeError("No A40")
        torch.set_num_threads(3)
        self.status.update(stage="loading inference", gpu=torch.cuda.get_device_name())
        from e4_cloud.speech import model
        from .engine import Engine
        from .rules import voice_check
        from flat_rasa.e4_whisper import speech_samples
        from collections import Counter
        import numpy as np
        import soundfile as sf

        asr = model()
        engine = Engine(Path("assets"), cfg, None, asr)
        inspected = []
        flags = Counter()

        # A separate interpreter keeps NeMo's dependencies away from the codec.
        def prepare_diar():
            subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "diarenv"], check=True)
            with open("diar.log", "wb") as log:
                subprocess.run(
                    [
                        "diarenv/bin/python",
                        "-m",
                        "pip",
                        "install",
                        "-q",
                        "--no-cache-dir",
                        "nemo_toolkit[asr]==2.6.2",
                        "transformers<5",
                        "huggingface-hub<1",
                        "numpy<2.3",
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=1000,
                    check=True,
                )
            d = c["speaker_model"]
            resource(
                "https://huggingface.co/" + d["repo"] + "/resolve/" + d["revision"] + "/" + d["filename"],
                Path(d["filename"]),
                d["sha256"],
            )

        Path("clips").mkdir(exist_ok=True)
        section = c["section_size"]
        with (
            ThreadPoolExecutor(1) as setup,
            ThreadPoolExecutor(10) as download,
            ThreadPoolExecutor(1) as upload,
        ):
            prep = setup.submit(prepare_diar)
            self.status["stage"] = "transcripts, alignment and eight codes"
            last = None
            for base in range(0, len(rows), section):
                subset = rows[base : base + section]
                block = []
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    for i, (entry, raw) in enumerate(
                        zip(subset, download.map(lambda r: self.get(r["ref"]), subset), strict=True), base
                    ):
                        self.status["checks"] += 1
                        row, data, codes = engine.process_clip(entry, raw, Path("clean.flac"))
                        if row.get("transcript_status"):
                            sf.write(
                                "clips/%05d.wav" % i, speech_samples(io.BytesIO(raw)), 16000, subtype="PCM_16"
                            )
                            self.status["whisper"] += 1
                        if row.get("audit_text") is not None:
                            self.status["sampled"] += 1
                        if data is not None:
                            if sha(data) != row["audio_sha256"] or sha(codes.tobytes()) != row["code_sha256"]:
                                raise ValueError("Candidate hash mismatch")
                            self.status["encoded"] += 1
                            b = io.BytesIO()
                            np.save(b, codes, allow_pickle=False)
                            z.writestr("audio/" + row["clip_id"] + ".flac", data)
                            z.writestr("codes/" + row["clip_id"] + ".npy", b.getvalue())
                        flags.update(row["flags"])
                        block.append(row)
                        inspected.append(
                            dict(
                                clip_id=row["clip_id"],
                                flags=row["flags"],
                                seconds=row["duration"],
                                cer=row.get("asr_agreement_cer"),
                                ref8_cer=row.get("ref8_cer"),
                                has_codes=data is not None,
                                section=base // section + 1,
                                **{key:row.get(key) for key in (
                                    "ctc_loss", "lead_ms", "trail_ms", "samples", "source_sha256",
                                    "code_sha256", "audio_sha256", "speaker", "source_id", "kind",
                                    "text_punct", "transcript_status", "hypothesis", "audit_text",
                                    "gain_db", "snr_db", "bandwidth_hz", "peak_db", "rms_db",
                                    "review_proof", "gaps", "lead_removed",
                                )},
                            )
                        )
                        self.status.update(done=i + 1, counts=dict(flags))
                    z.writestr("candidates.json", encode(block))
                if last:
                    last.result()
                last = upload.submit(self.publish, "part-%03d" % (base // section + 1), buf.getvalue())
            if last:
                last.result()
            if c.get("stage_candidates") and not self.status["encoded"]:
                raise RuntimeError("No usable codebooks")
            self.status["stage"] = "speaker analysis dependencies"
            prep.result()
        del engine, asr
        torch.cuda.empty_cache()
        self.status["stage"] = "speaker changes and overlaps"
        with open("diar.log", "ab") as log:
            subprocess.run(
                ["diarenv/bin/python", "-m", "e6_prep.cloud", "--voices"],
                check=True,
                timeout=2400,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        speakers = json.load(open("voices.json"))
        for i, r in enumerate(inspected):
            if str(i) not in speakers:
                if r["cer"] is not None:
                    raise ValueError("Missing voice decision")
                continue
            info = voice_check(speakers[str(i)], r["seconds"], c["speakers"])
            r["flags"].extend(info.pop("flags"))
            r.update(info)
        if c.get("stage_candidates"):
            import statistics
            median = statistics.median(r["ctc_loss"] for r in inspected if r["ctc_loss"] is not None)
            self.status["cohort_median"] = median
            for r in inspected:
                r["flags"] = sorted(set(r["flags"]) - {"high_loss"})
                if r["ctc_loss"] is not None and r["ctc_loss"] > 3 * median:
                    r["flags"].append("high_loss")
        self.publish("voices", encode(speakers))
        self.publish("results", encode(inspected))
        bad = sum(bool(x["flags"]) for x in inspected)
        self.status.update(
            stage="review" if bad / len(rows) > c["quality"]["max_excluded_fraction"] else "pilot_complete",
            review=bad,
            counts=dict(Counter(f for r in inspected for f in r["flags"])),
            verified=len(inspected),
        )


def voices():
    c = json.load(open("data.json"))["profile"]
    model = diarize(c)
    paths = sorted(Path("clips").glob("*.wav"))
    results = {}
    for i in range(0, len(paths), 8):
        group = paths[i : i + 8]
        preds = model.diarize(
            audio=[str(p.resolve()) for p in group], batch_size=len(group), num_workers=0, verbose=False
        )
        for p, labels in zip(group, preds, strict=True):
            results[str(int(p.stem))] = [str(x) for x in labels]
    Path("voices.json").write_bytes(encode(results))


def main():
    job = Runner(json.load(sys.stdin))
    job.status.update(stage="starting", backups={})
    t = threading.Thread(target=job.poll, daemon=True)
    t.start()
    try:
        job.run()
    except Exception as e:
        job.status.update(
            stage="error",
            error=type(e).__name__,
            trace=[[Path(x.filename).name, x.lineno] for x in traceback.extract_tb(e.__traceback__)[-7:]],
        )
        logs = {f.name: f.read_text(errors="replace")[-9000:] for f in Path(".").glob("*.log")}
        logs["failure"] = traceback.format_exc()[-3500:]
        job.publish("diagnostic", encode(logs))
    finally:
        job.finished.set()
        t.join()
        job.put("progress", encode(dict(job.status, stamp=time.time(), finished=True)))


if __name__ == "__main__":
    if "--voices" in sys.argv:
        voices()
    else:
        main()
