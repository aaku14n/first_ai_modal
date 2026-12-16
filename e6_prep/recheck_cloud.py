"""Targeted second pass on verified E6 encrypted sections. No direct publication."""

import base64
import io
import json
import os
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, unpack
from e5_prep.gpu_worker import retry
from e5_prep.storage import encode, sha

from .cloud import Runner, install, resource


def padding(lead, trail):
    return (max(0, 50 - lead) if lead < 30 else 0, max(0, 150 - trail) if trail < 100 else 0)


def shift(ends, gaps, left, right):
    if not ends or min(left, right) < 0:
        raise ValueError("Invalid edges")
    new = [t + left for t in ends]
    new[-1] += right
    quiet = [(a + left, b + left) for a, b in gaps]
    if left:
        quiet.insert(0, (0, left))
    if right:
        quiet.append((new[-1] - right, new[-1]))
    return new, quiet


def review_clip(entry, proof, data, codes, model, codec, threshold):
    import numpy as np
    import soundfile as sf

    from flat_rasa.e4_whisper import speech_samples
    from flat_rasa.e5_gaps import guidance
    from flat_rasa.syspin import quiet
    from streaming_tts.monitoring import normalized

    from .engine import score

    k = entry["clip_id"]
    group = proof["flags"][0]
    if (
        k != proof["clip_id"]
        or not entry["cleared"]
        or proof["source_sha256"] != entry["source_sha256"]
        or entry["split"] != "train"
        or proof["audio_sha256"] != sha(data)
        or proof["code_sha256"] != sha(codes.astype("<i2").tobytes())
        or entry["text_punct"] != proof["text_punct"]
        or entry["speaker"] != proof["speaker"]
        or proof["speakers_detected"] != 1
        or proof["overlap_s"] != 0
        or entry["audio_sha256"] != proof["audio_sha256"]
        or entry["code_sha256"] != proof["code_sha256"]
    ):
        raise ValueError("Parent mismatch")
    pcm, sr = sf.read(io.BytesIO(data), dtype="int16")
    if (
        sr != 24000
        or pcm.ndim != 1
        or len(pcm) != entry["samples"]
        or codes.shape != ((len(pcm) + 1919) // 1920, 8)
    ):
        raise ValueError("Wrong input shape")
    y = pcm.astype("float32") / 32768
    lead, trail = quiet(y) * 10, quiet(y[::-1]) * 10
    row = dict(
        entry,
        original_flags=entry["flags"],
        flags=[],
        training_ready=False,
        parent_audio_sha256=sha(data),
        parent_code_sha256=entry["code_sha256"],
        previous_cer=proof["cer"],
        review_group=group,
        sentence_type="unknown",
        speakers_detected=1,
        overlap_s=0,
        lead_ms=lead,
        trail_ms=trail,
    )
    flags = row["flags"]
    # The second pass uses the normalized clip and a wider search. No reference text prompt.
    hyp, cer, wer = score(model, speech_samples(io.BytesIO(data)), row["text"], 5)
    row.update(recheck_hypothesis=hyp, recheck_cer=cer, recheck_wer=wer)
    expected = normalized(row["text"]).split()
    observed = normalized(hyp).split()
    if not observed or not expected or (observed[0], observed[-1]) != (expected[0], expected[-1]):
        flags.append("verify_edge_words")
    if group == "transcript_review":
        if cer > threshold:
            flags.append("transcript_review")
        else:
            row.update(transcript_status="pass", text_source="asr_agreed", asr_agreement_cer=cer)
        if not 30 <= lead <= 80 or not 100 <= trail <= 250:
            flags.append("edge_review")
    elif group == "edge_review":
        if row["transcript_status"] != "pass":
            flags.append("transcript_review")
        if cer > threshold and not row.get("review_proof"):
            flags.append("asr_recheck")
        # Quiet padding never repairs speech truncated at the edge. Keep abrupt edges for listening.
        for side, samples in (("start", y[:120]), ("end", y[-120:][::-1])):
            if abs(samples[0]) >= 0.02 or np.mean(samples**2) >= 1e-4:
                flags.append("active_" + side)
        left, right = padding(lead, trail)
        if len(y) + 24 * (left + right) > 360000:
            flags.append("length")
        if not flags and (left or right):
            a, b = 24 * left, 24 * right
            padded = np.pad(pcm, (a, b))
            if not np.array_equal(padded[a : a + len(pcm)], pcm):
                raise ValueError("Sample drift")
            ends, gaps = shift(row["ctc_ends_samples"], row["gaps"], a, b)
            dest = Path("padded.flac")
            sf.write(dest, padded, 24000, subtype="PCM_16")
            if not np.array_equal(sf.read(dest, dtype="int16")[0], padded):
                raise ValueError("Lossless round trip failed")
            data = dest.read_bytes()
            z = padded.astype("float32") / 32768
            row.update(
                samples=len(padded),
                duration_s=len(padded) / 24000,
                ctc_ends_samples=ends,
                gaps=gaps,
                lead_ms=quiet(z) * 10,
                trail_ms=quiet(z[::-1]) * 10,
                added_ms=[left, right],
                rms_db=float(10 * np.log10(np.mean(z.astype(float) ** 2))),
                audio_sha256=sha(data),
                pauses=[
                    dict(p, start_s=p["start_s"] + a / 24000, end_s=p["end_s"] + a / 24000)
                    for p in row["pauses"]
                ],
            )
            q, n = codec.encode(dest, whole_clip=True)
            codes = q.numpy().astype("<i2")
            if n != len(z):
                raise ValueError("Encoding length")
            row["code_sha256"] = sha(codes.tobytes())
            if row["audit"]:
                import torch
                import torchaudio

                recon = np.concatenate(list(codec.decode_frames(q)))[:n]
                x = torchaudio.functional.resample(torch.from_numpy(recon), 24000, 16000).numpy()
                row["ref8_text"], row["ref8_cer"], row["ref8_wer"] = score(model, x, row["text"], 1)
        if not 30 <= row["lead_ms"] <= 80 or not 100 <= row["trail_ms"] <= 250:
            flags.append("edge_review")
    else:
        raise ValueError("Wrong group")
    if not flags:
        if (
            codes.shape != (len(guidance(row)), 8)
            or not 0 <= codes.min() <= codes.max() < 2048
            or row["peak_db"] > -1
        ):
            raise ValueError("Verification failed")
        if row["phone_ids"] != entry["phone_ids"] or normalized(row["text_punct"]) != normalized(row["text"]):
            raise ValueError("Text or phone drift")
    return row, data, codes


class Recheck(Runner):
    def read_section(self, idx):
        name = f"part-{idx:03d}"

        def fetch():
            res = requests.get(self.cfg["previous"][name], timeout=(12, 150))
            res.raise_for_status()
            return res.content

        encrypted = retry(fetch)
        body = self.old.decrypt(encrypted[:12], encrypted[12:], name.encode())
        if sha(body) != self.cfg["receipts"][name]["sha256"]:
            raise ValueError("Source section digest mismatch")
        return body

    def run(self):
        for path, h in self.cfg["hashes"].items():
            if digest(Path(path)) != h:
                raise ValueError("Package drift")
        self.old = AESGCM(base64.b64decode(os.environ.pop("E6_PREVIOUS_KEY")))
        cfg = json.loads(Path("data.json").read_bytes())
        inputs = {r["clip_id"]: r for r in cfg["rows"]}
        if len(inputs) != self.cfg["limit"]:
            raise ValueError("Wrong membership")
        self.status.update(stage="loading models", reused=0, padded=0, review=0)
        with ThreadPoolExecutor(1) as pool:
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
        import numpy as np
        import torch

        if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A40")
        torch.set_num_threads(3)
        from e4_cloud.speech import model
        from streaming_tts.codec import MimiCodec

        asr = model()
        codec = MimiCodec(Path("assets/receipt.json"), device="cuda", codebooks=8)
        if codec.identity != cfg["codec"]:
            raise ValueError("Mimi identity")
        report = []
        self.status.update(stage="edge and transcript checks")
        last = None
        with ThreadPoolExecutor(2) as reads, ThreadPoolExecutor(1) as upload, torch.inference_mode():
            indices = sorted({x["section"] for x in inputs.values()})
            pending = {i: reads.submit(self.read_section, i) for i in indices[:2]}
            for n, i in enumerate(indices):
                if n + 2 < len(indices):
                    j = indices[n + 2]
                    pending[j] = reads.submit(self.read_section, j)
                buf = io.BytesIO()
                selected = []
                with (
                    zipfile.ZipFile(io.BytesIO(pending.pop(i).result())) as source,
                    zipfile.ZipFile(buf, "w") as dest,
                ):
                    for r in json.loads(source.read("candidates.json")):
                        k = r["clip_id"]
                        if k not in inputs:
                            continue
                        if inputs[k]["section"] != i:
                            raise ValueError("Mismatched source section")
                        a = "audio/" + k + ".flac"
                        c = "codes/" + k + ".npy"
                        row, audio, codes = review_clip(
                            r,
                            inputs[k],
                            source.read(a),
                            np.load(io.BytesIO(source.read(c)), allow_pickle=False),
                            asr,
                            codec,
                            cfg["threshold"],
                        )
                        self.status["checks"] += 1
                        self.status["whisper"] += 1
                        if not row["flags"]:
                            selected.append(row)
                            tmp = io.BytesIO()
                            np.save(tmp, codes, allow_pickle=False)
                            dest.writestr(a, audio)
                            dest.writestr(c, tmp.getvalue())
                            self.status["encoded"] += 1
                            self.status["padded" if "added_ms" in row else "reused"] += 1
                        else:
                            self.status["review"] += 1
                        fields = (
                            "clip_id",
                            "speaker",
                            "style_id",
                            "review_group",
                            "flags",
                            "previous_cer",
                            "recheck_cer",
                            "recheck_hypothesis",
                            "text_punct",
                            "samples",
                            "added_ms",
                            "lead_ms",
                            "trail_ms",
                            "audio_sha256",
                            "code_sha256",
                        )
                        report.append(dict(section=i, **{f: row.get(f) for f in fields}))
                        self.status["done"] = len(report)
                    dest.writestr("candidates.json", encode(selected))
                if last:
                    last.result()
                last = upload.submit(self.publish, f"part-{i:03d}", buf.getvalue())
            if last:
                last.result()
        if len(report) != len(inputs) or {x["clip_id"] for x in report} != set(inputs):
            raise ValueError("Incomplete coverage")
        counts = Counter(f for x in report for f in x["flags"])
        self.publish(
            "results", encode(dict(rows=report, processed=len(report), published=0, reasons=dict(counts)))
        )
        self.status.update(
            stage="review" if self.status["review"] else "complete", verified=len(report), counts=dict(counts)
        )


def main(worker=Recheck):
    job = worker(json.load(sys.stdin))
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
