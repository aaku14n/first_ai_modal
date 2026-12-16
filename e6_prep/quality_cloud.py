"""Final cloud screening for E6 candidates, keeping suspect clips outside the delivery."""

import base64
import io
import json
import os
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, unpack
from e5_prep.gpu_worker import retry
from e5_prep.storage import encode, sha

from .cloud import Runner, install, resource
from .edge_limit import POLICY, UnsafeEdge, trimmed
from .padding import PAD_POLICY, add_silence, restore_audio
from .recheck_cloud import main

MODELS = {
    "voice": (
        "microsoft/wavlm-base-plus-sv",
        "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
        "pytorch_model.bin",
        "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
    ),
    "events": (
        "MIT/ast-finetuned-audioset-10-10-0.4593",
        "f826b80d28226b62986cc218e5cec390b1096902",
        "model.safetensors",
        "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d",
    ),
}


def stage(name):
    repo, revision, weight, h = MODELS[name]
    path = Path(name)
    path.mkdir(exist_ok=True)
    root = f"https://huggingface.co/{repo}/resolve/{revision}/"
    for file in ("config.json", "preprocessor_config.json"):

        def fetch(file=file):
            res = requests.get(root + file, timeout=40)
            res.raise_for_status()
            return res.json()

        (path / file).write_bytes(encode(retry(fetch)))
    resource(root + weight, path / weight, h)


class Screen:
    def __init__(self):
        import torch
        from transformers import (
            ASTFeatureExtractor,
            ASTForAudioClassification,
            Wav2Vec2FeatureExtractor,
            WavLMForXVector,
        )

        self.speaker = (
            WavLMForXVector.from_pretrained("voice", local_files_only=True, weights_only=True).cuda().eval()
        )
        self.features = Wav2Vec2FeatureExtractor.from_pretrained("voice", local_files_only=True)
        self.events = (
            ASTForAudioClassification.from_pretrained("events", local_files_only=True, use_safetensors=True)
            .cuda()
            .eval()
        )
        self.mel = ASTFeatureExtractor.from_pretrained("events", local_files_only=True)
        self.tags = [137, 504, 511, 512, 513]
        if [self.events.config.id2label[i].lower() for i in self.tags] != [
            "music",
            "sound effect",
            "reverberation",
            "echo",
            "noise",
        ]:
            raise ValueError("Label mismatch")
        self.torch = torch

    def embed(self, x):
        feat = self.features(
            x, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True
        )
        z = self.speaker(**feat.to("cuda")).embeddings.float()
        return self.torch.nn.functional.normalize(z, dim=1).cpu().numpy()

    def evaluate(self, signals):
        import numpy as np

        voices = self.embed(signals)
        if not np.isfinite(voices).all():
            raise ValueError("Invalid voice measurement")
        # Independent 2 s windows with 1 s stride and an explicit tail window.
        chunks = []
        starts = [0]
        event_windows = []
        owners = []
        for i, x in enumerate(signals):
            offsets = list(range(0, len(x) - 32000 + 1, 16000))
            if not offsets or offsets[-1] != len(x) - 32000:
                offsets.append(max(0, len(x) - 32000))
            chunks.extend(x[a : a + 32000] for a in offsets)
            starts.append(len(chunks))
            event_windows.append(x[:160000])
            owners.append(i)
            if len(x) > 160000:
                event_windows.append(x[-160000:])
                owners.append(i)
        windows = np.concatenate([self.embed(chunks[i : i + 32]) for i in range(0, len(chunks), 32)])
        mel = self.mel(event_windows, sampling_rate=16000, return_tensors="pt")
        probs = self.events(**mel.to("cuda")).logits.sigmoid()[:, self.tags].float().cpu().numpy()
        if not np.isfinite(probs).all() or not np.isfinite(windows).all():
            raise ValueError("Invalid window measurement")
        for i, v in enumerate(voices):
            p = probs[np.asarray(owners) == i].max(0)
            yield (
                v,
                windows[starts[i] : starts[i + 1]],
                dict(zip(["music", "effect", "reverb", "echo", "noise"], map(float, p), strict=False)),
            )


def edge_audio(record, data, raw_codes, codec, asr, pad=False):
    import numpy as np
    import soundfile as sf

    from flat_rasa.e4_whisper import speech_samples
    from flat_rasa.e5_gaps import guidance
    from flat_rasa.syspin import quiet

    pcm, sr = sf.read(io.BytesIO(data), dtype="int16")
    if sr != 24000 or pcm.ndim != 1 or len(pcm) != record["samples"]:
        raise ValueError("PCM drift")
    if pad:
        record, pcm = add_silence(record, pcm)
    y = pcm.astype("float32") / 32768
    lead, trail = quiet(y) * 10, quiet(y[::-1]) * 10
    try:
        if not record.get("ctc_ends_samples"):
            raise UnsafeEdge("missing_alignment")
        row = trimmed(record, lead, trail)
    except UnsafeEdge as err:
        if not pad:
            raise
        # Preserve a padded listening copy even when timing cannot be used.
        left, right = [(x - 50) * 24 if x > 60 else 0 for x in (lead, trail)]
        row = dict(
            record,
            cut_samples=[left, right],
            lead_ms=lead - left // 24,
            trail_ms=trail - right // 24,
            samples=len(pcm) - left - right,
            timing_hold=str(err),
        )
        for key in ("ctc_ends_samples", "pauses", "gaps"):
            row.pop(key, None)
    if pad:
        row.update(edge_policy=PAD_POLICY, duration_s=row["samples"] / 24000)
    a, b = row["cut_samples"]
    end = len(y) - b
    # Every discarded 10 ms block must satisfy the same quiet detector.
    for region in (y[:a], y[end:]):
        if len(region) and (
            (region.reshape(-1, 240) ** 2).mean(1).max() >= 1e-5 or abs(region).max() >= 0.02
        ):
            raise UnsafeEdge("activity_at_cut")
    kept = pcm[a:end]
    z = y[a:end]
    if [quiet(z) * 10, quiet(z[::-1]) * 10] != [row["lead_ms"], row["trail_ms"]]:
        raise UnsafeEdge("edge_drift")
    # Record the floor at both ends, distinct from a confirmed diagnosis of noise.
    row["edge_db"] = [float(10 * np.log10(max(1e-12, float(np.mean(seg**2))))) for seg in (z[:720], z[-720:])]
    frames = (len(kept) + 1919) // 1920
    if not row.get("timing_hold"):
        try:
            if len(guidance(row)) != frames:
                raise ValueError("Frame count")
        except (AssertionError, ValueError) as exc:
            if not pad:
                raise UnsafeEdge("timing_after_trim") from exc
            row["timing_hold"] = "timing_after_trim"
    if a or b or raw_codes is None or (pad and any(row["added_ms"])):
        path = Path("edge50.flac")
        sf.write(path, kept, 24000, subtype="PCM_16")
        if not np.array_equal(sf.read(path, dtype="int16")[0], kept):
            raise ValueError("Lossless trim failed")
        data = path.read_bytes()
        codes, n = codec.encode(path, whole_clip=True)
        if n != len(kept):
            raise ValueError("Mimi length")
        raw_codes = codes.numpy().astype("<i2")
        row.update(
            rms_db=float(10 * np.log10(np.mean(z.astype(float) ** 2))),
            peak_db=float(20 * np.log10(abs(z).max())),
            audio_sha256=sha(data),
            code_sha256=sha(raw_codes.tobytes()),
        )
        for key in ("ref8_text", "ref8_cer", "ref8_wer"):
            row.pop(key, None)
        if not pad and row["audit"] and not row.get("skip_reference") and not row.get("timing_hold"):
            import torch
            import torchaudio

            recon = np.concatenate(list(codec.decode_frames(codes)))[:n]
            x = torchaudio.functional.resample(torch.from_numpy(recon), 24000, 16000).numpy()
            sample = sha(row["clip_id"].encode())
            np.save(sample + ".npy", x, allow_pickle=False)
            asr[row["clip_id"]] = dict(file=sample + ".npy", text=row["text"])
    if (
        raw_codes.shape != (frames, 8)
        or raw_codes.min() < 0
        or raw_codes.max() >= 2048
        or row["peak_db"] > -1
    ):
        raise ValueError("Output mismatch")
    return row, data, raw_codes, None if row.get("skip_reference") else speech_samples(io.BytesIO(data))


def screen_flags(event, purity):
    # Conservative listening triage only, never automated identity approval.
    flags = []
    if purity < 0.85:
        flags.append("speaker_consistency")
    if event["music"] >= 0.25:
        flags.append("possible_music")
    if event["effect"] >= 0.20:
        flags.append("possible_effect")
    if event["noise"] >= 0.30:
        flags.append("possible_noise")
    if max(event["reverb"], event["echo"]) >= 0.25:
        flags.append("possible_echo")
    return flags


def checked_padding(body, targets, path):
    import numpy as np
    import soundfile as sf
    from flat_rasa.syspin import quiet
    from .padding import add_ms

    expected = {k for k, v in targets.items() if v["section"] == path}
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        rows = json.loads(z.read("pending.json"))
        if not expected or len(rows) != len(expected) or {r["clip_id"] for r in rows} != expected:
            raise ValueError("Incomplete padded section")
        for row in rows:
            k = row["clip_id"]
            proof = targets[k]
            flags = list(proof["flags"])
            if row.get("timing_hold"):
                flags.append(row["timing_hold"])
            if not (
                row["flags"] == flags
                and row["split"] == "train"
                and row["cleared"]
                and row["training_ready"] is False
                and row["edge_policy"] == PAD_POLICY
                and row["source_sha256"] == proof["source_sha256"]
                and row["source_id"] == proof["source_id"]
                and row["speaker"] == proof["speaker_label"]
                and row["style_id"] == proof["style_id"]
                and row.get("text_punct") == proof["transcript"]
                and row["sentence_type"] == "unknown"
                and row["added_ms"] == add_ms(*row["before_ms"])
                and row["peak_db"] <= -1
            ):
                raise ValueError("Padded metadata mismatch")
            audio = z.read("audio/" + k + ".flac")
            codes = np.load(io.BytesIO(z.read("codes/" + k + ".npy")), allow_pickle=False)
            pcm, sr = sf.read(io.BytesIO(audio), dtype="int16")
            if (
                sha(audio) != row["audio_sha256"]
                or sr != 24000
                or pcm.ndim != 1
                or len(pcm) != row["samples"]
                or codes.shape != ((len(pcm) + 1919) // 1920, 8)
                or codes.dtype.kind not in "iu"
                or codes.min() < 0
                or codes.max() >= 2048
                or sha(codes.astype("<i2").tobytes()) != row["code_sha256"]
            ):
                raise ValueError("Padded content mismatch")
            y = pcm.astype("float32") / 32768
            edges = [quiet(y) * 10, quiet(y[::-1]) * 10]
            if edges != [row["lead_ms"], row["trail_ms"]] or any(not 50 <= e <= 60 for e in edges):
                raise ValueError("Invalid saved padding")
    return rows


class Quality(Runner):
    def fetch_input(self, path, targets):
        ref = self.cfg.get("restored", {}).get(path)
        if ref:

            def get():
                res = requests.get(ref["url"], timeout=(15, 180))
                res.raise_for_status()
                return res.content

            try:
                raw = retry(get)
                clear = self.restore_cipher.decrypt(raw[:12], raw[12:], ref["name"].encode())
                if ref["sha256"] and sha(clear) != ref["sha256"]:
                    raise ValueError("Prior section digest mismatch")
                rows = checked_padding(clear, targets, path)
                return clear, rows
            except Exception as err:
                if ref["sha256"]:
                    raise
                self.status["unconfirmed_rebuild"] = type(err).__name__
        return self.fetch_section(path), None

    def fetch_section(self, path):
        ref = self.source["sections"][path]
        cipher = self.ciphers[ref["run"] == self.source["parent"]]

        def get():
            res = requests.get(self.cfg["previous"][path], timeout=(15, 180))
            res.raise_for_status()
            return res.content

        raw = retry(get)
        clear = cipher.decrypt(raw[:12], raw[12:], ref["part"].encode())
        if sha(clear) != ref["sha256"]:
            raise ValueError("Input section digest")
        return clear

    def run(self):
        for file, h in self.cfg["hashes"].items():
            if digest(Path(file)) != h:
                raise ValueError("Package drift")
        self.ciphers = [
            AESGCM(base64.b64decode(os.environ.pop(k))) for k in ("E6_RECHECK_KEY", "E6_PREVIOUS_KEY")
        ]
        assets_key = base64.b64decode(os.environ.pop("E6_MODEL_KEY"))
        if self.cfg.get("restored"):
            self.restore_cipher = AESGCM(base64.b64decode(os.environ.pop("E6_RESTORE_KEY")))
        self.status["restored"] = 0
        self.source = json.loads(Path("data.json").read_bytes())
        targets = {r["clip_id"]: r for r in self.source["rows"]}
        pad = self.source["edge_policy"] == PAD_POLICY
        if len(targets) != self.cfg["limit"] or (not pad and self.source["edge_policy"] != POLICY):
            raise ValueError("Snapshot drift")
        self.status.update(
            stage="loading quality models", review=0, trimmed=0, rewritten=0, padded=0, reused=0
        )
        with ThreadPoolExecutor(3) as pool:
            downloads = [pool.submit(stage, n) for n in MODELS]
            downloads.append(
                pool.submit(resource, self.cfg["models"], Path("models.enc"), self.cfg["digest"])
            )
            install(
                [
                    "soundfile",
                    "moshi==0.2.13",
                    "faster-whisper==1.1.1",
                    "ctranslate2==4.6.0",
                    "huggingface-hub==0.36.0",
                    "transformers==4.54.1",
                    "pillow",
                    "pytest",
                    "numpy<2.3",
                    "espeakng-loader==0.2.4",
                ],
                "install",
            )
            for f in downloads:
                f.result()
            unpack(Path("models.enc"), Path("."), "models", assets_key)
        import numpy as np
        import torch

        if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A40")
        torch.set_num_threads(3)
        import threading
        import time

        def utilization():
            import subprocess

            while True:
                try:
                    sample = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=5,
                        text=True,
                    )
                    util, used, total = map(int, sample.strip().split(","))
                    self.status.update(
                        gpu_pct=util, gpu_memory_mb=used, gpu_total_mb=total, gpu_sample_time=time.time()
                    )
                except (OSError, ValueError, subprocess.SubprocessError):
                    return
                time.sleep(8)

        threading.Thread(target=utilization, daemon=True).start()
        from streaming_tts.codec import MimiCodec

        asr = {}
        codec = MimiCodec(Path("assets/receipt.json"), device="cuda", codebooks=8)
        if codec.identity != self.source["codec"]:
            raise ValueError("Codec mismatch")
        screen = Screen()
        records = {}
        summaries = {}
        measures = {}
        signals = []
        ids = []
        self.status.update(stage="edges, audio codes and voice checks")

        def flush():
            if signals:
                for k, result in zip(ids, screen.evaluate(signals), strict=True):
                    measures[k] = result
                signals.clear()
                ids.clear()

        paths = sorted(self.source["sections"])
        order = sorted(
            paths, key=lambda p: self.cfg.get("restored", {}).get(p, {}).get("sha256", "") is not None
        )
        with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(2) as uploader, torch.inference_mode():
            transfers = []
            pending = {p: pool.submit(self.fetch_input, p, targets) for p in order[:4]}
            for pos, path in enumerate(order):
                j = paths.index(path)
                if pos + 4 < len(order):
                    p = order[pos + 4]
                    pending[p] = pool.submit(self.fetch_input, p, targets)
                body, cached = pending.pop(path).result()
                if cached is not None:
                    from flat_rasa.e4_whisper import speech_samples

                    with zipfile.ZipFile(io.BytesIO(body)) as z:
                        for r in cached:
                            k = r["clip_id"]
                            if k in summaries:
                                raise ValueError("Duplicate restored clip")
                            summaries[k] = {
                                field: r[field]
                                for field in (
                                    "clip_id",
                                    "speaker",
                                    "style_id",
                                    "flags",
                                    "added_ms",
                                    "before_ms",
                                    "lead_ms",
                                    "trail_ms",
                                    "cut_samples",
                                    "samples",
                                    "edge_db",
                                    "audio_sha256",
                                    "code_sha256",
                                    "peak_db",
                                )
                            }
                            summaries[k].update(staged_section=j + 1, training_ready=False, recovered=True)
                            if not r["flags"]:
                                r.update(
                                    _disk=str(len(records)),
                                    prior_flags=[],
                                    speakers_detected=1,
                                    overlap=False,
                                )
                                audio = z.read("audio/" + k + ".flac")
                                Path(r["_disk"] + ".flac").write_bytes(audio)
                                Path(r["_disk"] + ".npy").write_bytes(z.read("codes/" + k + ".npy"))
                                records[k] = r
                                signals.append(speech_samples(io.BytesIO(audio)))
                                ids.append(k)
                                if len(ids) >= 8:
                                    flush()
                            self.status["restored"] += 1
                            self.status["reused"] += 1
                            self.status["trimmed"] += int(any(r["cut_samples"]))
                            self.status["padded"] += int(any(r["added_ms"]))
                            self.status.update(done=len(summaries), checks=len(summaries))
                    transfers.append(uploader.submit(self.publish, f"padded-{j + 1:03d}", body))
                    if len(transfers) >= 2:
                        transfers.pop(0).result()
                    continue
                if pad:
                    buffer = io.BytesIO()
                    archive = zipfile.ZipFile(buffer, "w")
                    staged = []
                with zipfile.ZipFile(io.BytesIO(body)) as z:
                    for row in json.loads(z.read("candidates.json")):
                        k = row["clip_id"]
                        if k not in targets or targets[k]["section"] != path:
                            continue
                        proof = targets[k]
                        if pad:
                            row.update(skip_reference=bool(proof["flags"]), prior_decisions=proof["flags"])
                            if proof["accepted_checks"]:
                                row.update(
                                    preparation_approval=proof["accepted_checks"],
                                    review_scope="supplied_words_for_preparation",
                                )
                            if (
                                row["source_sha256"] != proof["source_sha256"]
                                or not row["cleared"]
                                or row["source_id"] != proof["source_id"]
                            ):
                                raise ValueError("Unexpected raw source")
                            if (
                                row.get("transcript_status") == "review"
                                and not proof["flags"]
                                and not proof["transcript_category_approval"]
                                and proof["recheck_cer"] is not None
                                and proof["recheck_cer"] <= 10
                            ):
                                row.update(
                                    transcript_status="pass",
                                    text_source="asr_agreed",
                                    asr_agreement_cer=proof["recheck_cer"],
                                )
                        if proof.get("transcript_category_approval"):
                            h = sha(encode([k, row["source_sha256"], row["text_punct"]]))
                            if (
                                h != proof["transcript_category_approval"]
                                or row["transcript_status"] != "review"
                            ):
                                raise ValueError("Invalid transcript override")
                            row.update(
                                original_transcript_status="review",
                                transcript_status="pass",
                                text_source="human",
                                review_scope="user_category_approval",
                                review_proof=h,
                            )
                        if (
                            k in summaries
                            or row["split"] != "train"
                            or row["speaker"] != proof["speaker_label"]
                            or row["style_id"] != proof["style_id"]
                            or row.get("text_punct") != proof["transcript"]
                            or (
                                row.get("transcript_status") != "pass"
                                and not row.get("skip_reference")
                                and not proof.get("accepted_checks")
                            )
                        ):
                            raise ValueError("Unexpected source metadata")
                        if proof.get("raw_ref"):
                            if not pad or "codes_missing" not in proof["flags"]:
                                raise ValueError("Unexpected raw input")
                            data = restore_audio(row, self.get(proof["raw_ref"]), self.source["quality"])
                            arr = None
                        else:
                            data = z.read("audio/" + k + ".flac")
                            arr = np.load(io.BytesIO(z.read("codes/" + k + ".npy")), allow_pickle=False)
                            if (
                                any(
                                    row[h] != proof[h]
                                    for h in ("source_sha256", "audio_sha256", "code_sha256")
                                )
                                or sha(data) != proof["audio_sha256"]
                                or sha(arr.astype("<i2").tobytes()) != proof["code_sha256"]
                            ):
                                raise ValueError("Content drift")
                        result = summaries[k] = dict(
                            clip_id=k,
                            speaker=row["speaker"],
                            style_id=row["style_id"],
                            flags=[],
                            training_ready=False,
                        )
                        try:
                            r, pcm, codes, x = edge_audio(row, data, arr, codec, asr, pad)
                        except UnsafeEdge as exc:
                            result["flags"] = [str(exc)]
                        else:
                            if pad:
                                flags = list(proof["flags"])
                                if r.get("timing_hold"):
                                    flags.append(r["timing_hold"])
                                if any(r["added_ms"]):
                                    self.status["padded"] += 1
                                result.update(
                                    flags=flags,
                                    added_ms=r["added_ms"],
                                    before_ms=r["before_ms"],
                                    staged_section=j + 1,
                                )
                                r.update(training_ready=False, flags=flags, sentence_type="unknown")
                                archive.writestr("audio/" + k + ".flac", pcm)
                                arrbuf = io.BytesIO()
                                np.save(arrbuf, codes, allow_pickle=False)
                                archive.writestr("codes/" + k + ".npy", arrbuf.getvalue())
                                staged.append(dict(r))
                            r.update(
                                prior_flags=r["flags"],
                                flags=result["flags"],
                                sentence_type="unknown",
                                speakers_detected=1,
                                overlap=False,
                            )
                            result.update(
                                {
                                    field: r[field]
                                    for field in (
                                        "lead_ms",
                                        "trail_ms",
                                        "cut_samples",
                                        "samples",
                                        "edge_db",
                                        "audio_sha256",
                                        "code_sha256",
                                        "peak_db",
                                    )
                                }
                            )
                            if sum(r["cut_samples"]):
                                self.status["trimmed"] += 1
                            if sum(r["cut_samples"]) or (pad and any(r["added_ms"])) or arr is None:
                                self.status["rewritten"] += 1
                            else:
                                self.status["reused"] += 1
                            if result["flags"]:
                                self.status.update(checks=len(summaries), done=len(summaries))
                                continue
                            r["_disk"] = str(len(records))
                            Path(r["_disk"] + ".flac").write_bytes(pcm)
                            np.save(r["_disk"] + ".npy", codes, allow_pickle=False)
                            records[k] = r
                            signals.append(x)
                            ids.append(k)
                            if len(ids) >= 8:
                                flush()
                        self.status.update(checks=len(summaries), done=len(summaries))
                if pad:
                    if not staged or len(staged) > 100:
                        raise ValueError("Wrong section membership")
                    archive.writestr("pending.json", encode(staged))
                    archive.close()
                    transfers.append(uploader.submit(self.publish, f"padded-{j + 1:03d}", buffer.getvalue()))
                    if len(transfers) >= 2:
                        transfers.pop(0).result()
            for transfer in transfers:
                transfer.result()
            flush()
        if set(summaries) != set(targets) or set(measures) != set(records) or not records:
            raise ValueError("Incomplete quality check")
        import subprocess
        import sys

        if pad and asr:
            raise ValueError("Padding cannot request another transcription")
        if asr:
            self.status.update(stage="isolated reference checks")
            Path("samples.json").write_bytes(encode(asr))
            try:
                subprocess.run(
                    [sys.executable, "-m", "e6_prep.quality_cloud", "--samples"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1300,
                    check=True,
                )
            except (subprocess.SubprocessError, OSError):
                self.status["sample_error"] = True
        for k, spec in asr.items():
            out = Path(spec["file"] + ".json")
            if out.exists():
                records[k].update(json.loads(out.read_bytes()))
                summaries[k]["ref8_cer"] = records[k]["ref8_cer"]
                self.status["whisper"] += 1
        self.status.update(stage="cross-source voice comparisons")
        groups = defaultdict(list)
        for k, r in records.items():
            groups[(r["source_id"], r["speaker"])].append(k)

        def unit(v):
            return v / max(float(np.linalg.norm(v)), 1e-9)

        labels = sorted(groups)
        matrix = np.stack([unit(np.mean([measures[k][0] for k in groups[g]], axis=0)) for g in labels])
        merge = []
        for i, g in enumerate(labels):
            similar = matrix @ matrix[i]
            for j in range(i):
                if similar[j] >= 0.80:
                    merge.append(dict(left=list(labels[j]), right=list(g), similarity=float(similar[j])))
            for k in groups[g]:
                v, windows, event = measures[k]
                own = float(np.clip(v @ matrix[i], -1, 1))
                # Window vote for the closest speaker label, pooling sources with the same label.
                votes = (windows @ matrix.T).argmax(axis=1)
                purity = sum(labels[j][1] == g[1] for j in votes) / len(votes)
                flags = screen_flags(event, purity)
                if k in asr and "ref8_cer" not in records[k]:
                    flags.append("reference_unscored")
                if len(groups[g]) < 2:
                    flags.append("single_example_identity")
                if labels[int((matrix @ v).argmax())][1] != g[1]:
                    flags.append("different_voice_label")
                details = dict(flags=flags, speaker_sim=own, speaker_purity=purity, event_scores=event)
                records[k].update(details)
                summaries[k].update(details)
        self.status.update(stage="uploading encrypted candidates")
        ids = sorted(summaries, key=lambda k: (bool(summaries[k]["flags"]), k))
        self.status["review"] = sum(bool(s["flags"]) for s in summaries.values())
        if pad:
            import random

            short = [k for k in ids if not summaries[k]["flags"]]
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for k in random.Random(314159).sample(short, min(len(short), 20)):
                    data = Path(records[k]["_disk"] + ".flac").read_bytes()
                    if sha(data) != summaries[k]["audio_sha256"]:
                        raise ValueError("Audit sample drift")
                    z.writestr(k + ".flac", data)
            self.publish("audit", buf.getvalue())
        with ThreadPoolExecutor(2) as pool:
            uploads = []
            for n in range(0, len(ids), 100):
                batch = ids[n : n + 100]
                buf = io.BytesIO()
                selected = []
                with zipfile.ZipFile(buf, "w") as z:
                    for k in batch:
                        s = summaries[k]
                        if s["flags"]:
                            continue
                        r = records[k]
                        disk = r.pop("_disk")
                        audio = Path(disk + ".flac").read_bytes()
                        codes = Path(disk + ".npy").read_bytes()
                        if (
                            sha(audio) != s["audio_sha256"]
                            or sha(np.load(io.BytesIO(codes), allow_pickle=False).astype("<i2").tobytes())
                            != s["code_sha256"]
                        ):
                            raise ValueError("Output hash")
                        z.writestr("audio/" + k + ".flac", audio)
                        z.writestr("codes/" + k + ".npy", codes)
                        selected.append(r)
                        s["section"] = n // 100 + 1
                        self.status["encoded"] += 1
                    z.writestr("candidates.json", encode(selected))
                    if n == 0:
                        z.writestr(
                            "speaker-centroids.json",
                            encode(
                                [
                                    dict(source=g[0], label=g[1], centroid=matrix[i].tolist())
                                    for i, g in enumerate(labels)
                                ]
                            ),
                        )
                uploads.append(pool.submit(self.publish, f"part-{n // 100 + 1:03d}", buf.getvalue()))
                if len(uploads) >= 2:
                    uploads.pop(0).result()
            for f in uploads:
                f.result()
        counts = Counter(f for s in summaries.values() for f in s["flags"])
        self.publish(
            "results",
            encode(
                dict(
                    processed=len(summaries),
                    published=0,
                    rows=[summaries[k] for k in ids],
                    reasons=dict(counts),
                    merge_checks=merge,
                    models=MODELS,
                    policy=self.source["edge_policy"],
                )
            ),
        )
        self.status.update(stage="review", verified=len(summaries), counts=dict(counts))


if __name__ == "__main__":
    import sys

    if "--samples" in sys.argv:
        import numpy as np

        from e4_cloud.speech import model

        from .engine import score

        asr = model()
        for x in json.loads(Path("samples.json").read_bytes()).values():
            try:
                hyp, cer, wer = score(asr, np.load(x["file"], allow_pickle=False), x["text"], 1)
                Path(x["file"] + ".json").write_bytes(encode(dict(ref8_text=hyp, ref8_cer=cer, ref8_wer=wer)))
            except RuntimeError:
                continue
    else:
        main(Quality)
