"""A40-only Hindi pilot. Read scoped sources and stage encrypted decisions separately."""

import base64
import io
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from itertools import islice
from pathlib import Path

from e4_cloud.store import digest, unpack
from e5_prep.storage import encode, sha

from .cloud import Runner, install, resource
from .fetch_indicvoices_hindi import SPEC, native_eligible, parquet_rows, require_a40
from .plan import read, sentence
from .rules import Hold


class Pilot(Runner):
    def download(self, split):
        ref = self.cfg[split]
        self.status["stage"] = "downloading Hindi " + split
        dest = Path(split + ".parquet")
        resource(ref["url"], dest, ref["sha"])
        return dest

    def run(self):
        for path, h in self.cfg["hashes"].items():
            if digest(Path(path)) != h:
                raise ValueError("Package mismatch")
        require_a40()
        self.status["stage"] = "reading source formats"
        install(["pyarrow>=18,<24", "soundfile==0.13.1", "numpy<2.3"], "source")
        import soundfile as sf
        import torch

        torch.set_num_threads(3)
        cfg = read(Path("data.json"))
        train = self.download("train")
        self.status["stage"] = "native audio and Hindi labels"
        rows = list(islice(parquet_rows(train, "train"), self.cfg["limit"]))
        if len(rows) != self.cfg["limit"]:
            raise ValueError("Short source")
        formats = Counter()
        results = []
        for i, r in enumerate(rows):
            result = dict(
                row=i,
                flags=[],
                has_codes=False,
                source_speaker_id=r.get("speaker_id"),
                language_original=r.get("lang"),
                scenario=r.get("scenario"),
                task_name=r.get("task_name"),
                source_style=r.get("style"),
                source_emotion=r.get("emotion"),
                gender=r.get("gender"),
                age_group=r.get("age_group"),
            )
            src = r["audio_filepath"]
            raw = src.get("bytes") if isinstance(src, dict) else None
            if not raw or len(raw) > 16000000:
                result["flags"].append("missing_or_oversize_audio")
            else:
                try:
                    info = sf.info(io.BytesIO(raw))
                    formats[f"{info.samplerate}Hz {info.channels}ch {info.subtype}"] += 1
                    result.update(native_rate=info.samplerate, duration=info.duration, source_digest=sha(raw))
                    if not native_eligible(info):
                        result["flags"].append("native_format")
                except sf.LibsndfileError:
                    result["flags"].append("unreadable")
            results.append(result)
        self.status.update(formats=dict(formats), checks=len(rows))
        if any(not r["flags"] for r in results):
            self.process(cfg, rows, results)
        for row in results:
            if not row["flags"] and not row["has_codes"]:
                raise ValueError("Missing outcome")
        held = sum(bool(x["flags"]) for x in results)
        report = dict(
            revision=SPEC["revision"],
            attribution=SPEC["attribution"],
            rows=results,
            native_formats=dict(formats),
            processed=len(rows),
            review=held,
            published=0,
            reasons=dict(Counter(f for x in results for f in x["flags"])),
            stop_for_review=held / len(rows) > cfg["profile"]["quality"]["max_excluded_fraction"],
        )
        self.publish("results", encode(report))
        self.status.update(
            stage="review" if report["stop_for_review"] else "pilot_complete",
            done=len(rows),
            review=held,
            counts=report["reasons"],
            verified=len(rows),
        )

    def process(self, cfg, rows, results):
        deny = set(cfg["prior_text_hashes"])
        count = 0
        for r in parquet_rows(self.download("valid"), "valid"):
            for key in ("text", "verbatim", "normalized"):
                if r.get(key):
                    deny.add(sentence(r[key]))
            count += 1
        if count != SPEC["valid_rows"]:
            raise ValueError("Validation membership")
        self.status["stage"] = "model dependencies"
        install(
            [
                "moshi==0.2.13",
                "faster-whisper==1.1.1",
                "ctranslate2==4.6.0",
                "huggingface-hub==0.36.0",
                "pillow",
                "pytest",
                "numpy<2.3",
                "espeakng-loader==0.2.4",
            ],
            "models",
        )
        import soundfile as sf
        import torch

        from flat_rasa.e4_whisper import speech_samples

        from .indicvoices_hindi_worker import pack
        from .prepare_indicvoices_hindi import metadata, prepare
        from .rules import voice_check

        candidates = {}
        Path("clips").mkdir()
        for i, (r, d) in enumerate(zip(rows, results, strict=True)):
            if d["flags"]:
                continue
            try:
                entry = metadata(r, 0, i, deny)
                candidates[i] = entry
                d.update(clip_id=entry["clip_id"], style=entry["style"], speaker=entry["speaker"])
                sf.write(
                    f"clips/{i:05d}.wav",
                    speech_samples(io.BytesIO(r["audio_filepath"]["bytes"])),
                    16000,
                    subtype="PCM_16",
                )
            except Hold as e:
                d["flags"].append(str(e))
        if not candidates:
            return
        self.status["stage"] = "speaker changes and overlaps"
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "diarenv"], check=True)
        with Path("speaker.log").open("wb") as f:
            for cmd in [
                [
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "nemo_toolkit[asr]==2.6.2",
                    "transformers<5",
                    "huggingface-hub<1",
                    "numpy<2.3",
                ],
                ["-m", "e6_prep.cloud", "--voices"],
            ]:
                subprocess.run(
                    ["diarenv/bin/python", *cmd], check=True, timeout=1050, stdout=f, stderr=subprocess.STDOUT
                )
        turns = read(Path("voices.json"))
        self.status["stage"] = "loading alignment, Whisper and Mimi"
        resource(self.cfg["models"], Path("models.enc"), self.cfg["digest"])
        unpack(Path("models.enc"), Path("."), "models", base64.b64decode(os.environ.pop("E6_MODEL_KEY")))
        from e4_cloud.speech import model

        from .engine import Engine

        engine = Engine(Path("assets"), cfg, None, model())
        out = io.BytesIO()
        self.status["stage"] = "transcripts, alignment and eight codes"
        with zipfile.ZipFile(out, "w") as z, torch.inference_mode():
            for i, entry in candidates.items():
                d = results[i]
                try:
                    evidence = voice_check(turns[str(i)], d["duration"], cfg["profile"]["speakers"])
                    d["flags"] += evidence.pop("flags")
                    entry.update(evidence, turns=turns[str(i)])
                    d.update(evidence)
                    if d["flags"]:
                        continue
                    if sentence(entry["text_norm"]) in deny:
                        raise Hold("duplicate_text")
                    row, audio, codes = prepare(rows[i], entry, engine, Path("clean.flac"))
                    if "hypothesis" in row:
                        self.status["whisper"] += 1
                    d.update(flags=row["flags"], cer=row.get("asr_agreement_cer"))
                    if not d["flags"] and audio is not None:
                        body = pack(row, audio, codes)
                        z.writestr(row["clip_id"] + ".zip", body)
                        d.update(has_codes=True, sha256=sha(body))
                        self.status["encoded"] += 1
                        deny.add(sentence(row["text_norm"]))
                except Hold as e:
                    d["flags"].append(str(e))
                finally:
                    self.status["done"] = i + 1
        if self.status["encoded"]:
            self.publish("part-001", out.getvalue())


def main():
    job = Pilot(json.load(sys.stdin))
    job.status.update(backups={}, encoded=0, total=job.cfg["limit"])
    poll = threading.Thread(target=job.poll, daemon=True)
    poll.start()
    try:
        job.run()
    except Exception as exc:
        trace = [[Path(x.filename).name, x.lineno] for x in traceback.extract_tb(exc.__traceback__)[-8:]]
        job.status.update(stage="error", error=type(exc).__name__, trace=trace)
        status = getattr(getattr(exc, "response", None), "status_code", None)
        job.publish(
            "diagnostic",
            encode(
                dict(
                    error=type(exc).__name__,
                    http=status,
                    trace=trace,
                    detail=str(exc)[:250]
                    if isinstance(exc, (KeyError, ValueError, ImportError)) and "://" not in str(exc)
                    else None,
                )
            ),
        )
    finally:
        job.finished.set()
        poll.join()
        job.put("progress", encode(dict(job.status, stamp=time.time(), finished=True)))


if __name__ == "__main__":
    main()
