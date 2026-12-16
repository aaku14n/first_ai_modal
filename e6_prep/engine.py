"""CUDA-only clip processing. A missing dependency must never become a clip rejection."""

import io, math
import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F
from e5_prep.process import Processor, pcm_digest
from e5_prep.storage import sha, encode
from streaming_tts.monitoring import normalized, distance
from flat_rasa.e4_ctc import features
from flat_rasa.e4_filter import classify
from flat_rasa.e4_gaps import measurements, protect, split_spans
from flat_rasa.e4_starts import choose, shifted
from flat_rasa.e4_whisper import speech_samples
from flat_rasa.e5_gaps import guidance
from flat_rasa.e5_levels import normalize
from flat_rasa.syspin import quiet
from flat_rasa.syspin_features import groups
from phoneme_targets import segment
from scratch_align_grid import path_for
from .rules import Hold, voice_check, punctuate, transcript_status, nfc


def score(model, x, text, beam):
    segments, _ = model.transcribe(
        x,
        language="hi",
        task="transcribe",
        beam_size=beam,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=False,
        max_new_tokens=440,
    )
    hyp = " ".join(s.text.strip() for s in segments).strip()
    a, b = normalized(text), normalized(hyp)
    left, right = a.replace(" ", ""), b.replace(" ", "")
    return hyp, 100 * distance(left, right) / len(left), 100 * distance(a.split(), b.split()) / len(a.split())


def read_clip(raw, row, quality):
    try:
        info = sf.info(io.BytesIO(raw))
        if (
            info.channels != 1
            or info.format != "WAV"
            or info.samplerate not in (24000, 48000)
            or info.subtype != "PCM_16"
        ):
            raise Hold("format")
        if not quality["min_duration_s"] <= info.duration <= quality["max_duration_s"]:
            raise Hold("length")
        if abs(info.duration - row["duration"]) > quality["max_duration_mismatch_s"]:
            raise Hold("duration_mismatch")
        y, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except sf.LibsndfileError as exc:
        raise Hold("unreadable") from exc
    if len(y) != info.frames or not len(y) or not np.isfinite(y).all() or not y.any():
        raise Hold("invalid_signal")
    row["clipping"] = bool(((y <= -1) | (y >= 32767 / 32768)).any())
    if row["clipping"]:
        row["flags"].append("clipping")
    if sr != 24000:
        y = torchaudio.functional.resample(torch.from_numpy(y), sr, 24000, lowpass_filter_width=32).numpy()
    try:
        before, after = quiet(y), quiet(y[::-1])
    except ValueError as exc:
        raise Hold("silence") from exc
    left, right = max(0, before - 5) * 240, max(0, after - 18) * 240
    row.update(lead_removed=left, tail_removed=right)
    result = y[left : len(y) - right]
    if len(result) < 48000:
        raise Hold("length")
    spec = torch.stft(
        torch.from_numpy(result).cuda(),
        1024,
        240,
        window=torch.hann_window(1024, device="cuda"),
        return_complex=True,
    )
    power = spec.abs().square().mean(1)
    row["bandwidth_hz"] = int(torch.where(power >= power.max() * 1e-5)[0].max().item() * 24000 / 1024)
    row["snr_db"] = row["checks"]["snr"]
    if row["snr_db"] < quality["min_snr"] or row["bandwidth_hz"] < quality["min_bandwidth_hz"]:
        row["flags"].append("noise")
    if row["checks"]["max_pause_s"] > quality["max_pause_s"]:
        row["flags"].append("split_review")
    return result


class Engine(Processor):
    def __init__(self, assets, cfg, diar, asr):
        if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
            raise RuntimeError("Expected A40")
        super().__init__("cuda", assets, cfg)
        self.diar, self.asr, self.cfg = diar, asr, cfg["profile"]
        self.seen = {k: set(v) for k, v in cfg["seen"].items()}
        self.seen.setdefault("pcm_sha256", set())
        self.blocked = set(cfg.get("blocked_sha256", []))
        self.reviewed = cfg.get("reviewed_marks", {})

    @torch.inference_mode()
    def align(self, row, y, path):
        gaps, _, onset = measurements(y)
        if onset is None:
            raise Hold("missing_onset")
        sf.write(path, y, 24000, subtype="PCM_16")
        item = dict(audio=str(path), audio_sha256=sha(path.read_bytes()), phones=groups(row["phonemes"]))
        try:
            _, x, ids = features([item], self.inventory)[0][0]
        except AssertionError as exc:
            raise Hold("incompatible_length") from exc
        logp = self.net(F.pad(x.T[None].cuda(), (0, 8)))[0, :, : len(x)].T.float().log_softmax(-1).cpu()
        loss = float(F.ctc_loss(logp[:, None], ids, [len(x)], [len(ids)]))
        if not math.isfinite(loss):
            raise Hold("nonfinite_ctc")
        try:
            ticks, peaks = segment(logp.numpy(), ids.numpy())
        except (ValueError, AssertionError) as exc:
            raise Hold("alignment_failed") from exc
        ends = [min(int(t) * 240, len(y)) for t in np.cumsum(ticks)]
        if not ends or ends[-1] != len(y) or min(np.diff([0] + ends)) <= 0:
            raise Hold("timing_invalid")
        gaps = protect(ends, gaps)
        if onset > 3600:
            first = int(path_for(logp.numpy(), ids.numpy(), raw=True)[0][0]) * 240
            early = bool((logp[: first // 240].argmax(-1) != 0).any())
            if (
                choose(y, onset, first, ends[0], early) != "candidate"
                or first - onset > 1200
                or any(a <= first < b for a, b in gaps)
            ):
                raise Hold("uncertain_start")
            try:
                ends, gaps = shifted(ends, gaps, first)
            except (AssertionError, ValueError) as exc:
                raise Hold("unsafe_trim") from exc
            y = y[first - 1200 :]
            row["lead_removed"] += first - 1200
            after = measurements(y)[2]
            if after is None or after > 3600:
                raise Hold("late_after_trim")
        spans = split_spans(ends, gaps)
        flags = classify(
            np.diff([0] + ends), loss, self.median, max(sum(b - a for a, b in group) for group in spans)
        )
        row["flags"].extend(name for name, bad in flags.items() if bad)
        row.update(ctc_loss=loss, ctc_ends_samples=ends, gaps=gaps, samples=len(y))
        return y

    @torch.inference_mode()
    def process_clip(self, entry, raw, path):
        row = dict(entry, flags=[], source_sha256=sha(raw))
        if row["source_sha256"] in self.blocked:
            row["flags"].append("user_excluded")
            return row, None, None
        if row["split"] != "train" or not row["cleared"]:
            raise ValueError("Protected input")
        try:
            y = read_clip(raw, row, self.cfg["quality"])
            x = speech_samples(io.BytesIO(raw))
            if self.diar is not None:
                turns = self.diar.diarize(
                    audio=[x], sample_rate=16000, batch_size=1, num_workers=0, verbose=False
                )[0]
                result = voice_check(turns, len(x) / 16000, self.cfg["speakers"])
                row["flags"] += result.pop("flags")
                row.update(result, turns=[str(t) for t in turns])
            row["hypothesis"], row["cer"], row["wer"] = score(self.asr, x, row["text"], 1)
            if row["audit"] or row["asr"].get("vosk_conf", 1) < self.cfg["quality"]["low_confidence"]:
                row["audit_text"], row["audit_cer"], row["audit_wer"] = score(self.asr, x, row["text"], 5)
            row["asr_agreement_cer"] = row.get("audit_cer", row["cer"])
            row["transcript_status"] = transcript_status(row["asr_agreement_cer"], self.cfg["quality"])
            if row["transcript_status"] == "pass":
                row["text_source"] = "asr_agreed"
            else:
                row["flags"].append("transcript_" + row["transcript_status"])
            from streaming_tts.syspin_frontend import runtime
            import unicodedata as ud

            try:
                current = [ud.normalize("NFD", p) for p in runtime(nfc(row.get("text_norm", row["text"])))]
            except ValueError as exc:
                raise Hold("phonemes") from exc
            if current != row["phonemes"]:
                row["flags"].append("g2p_disagreement")
            if any(p not in self.vocab or self.vocab[p] > 80 for p in current):
                raise Hold("phonemes")
            row.update(phonemes=current, g2p_version="syspin-runtime-espeakng-0.2.4")
            if row["source_sha256"] in self.seen["source_sha256"]:
                raise Hold("duplicate")
            row["pcm_sha256"] = pcm_digest(y)
            if (
                row["source_sha256"] in self.seen["source_sha256"]
                or row["pcm_sha256"] in self.seen["pcm_sha256"]
            ):
                row["flags"].append("duplicate_audio")
            y = self.align(row, y, path)
            row.update(punctuate(row, self.vocab, self.cfg["punctuation"]))
            proof = sha(encode([row["clip_id"], row["ref"], row["text"], row["text_punct"]]))
            if self.reviewed.get(row["clip_id"]) == proof:
                row.update(original_transcript_status=row["transcript_status"], transcript_status="pass",
                           text_source="human_corrected", review_proof=proof)
                row["flags"] = [f for f in row["flags"] if f not in {"transcript_reject","transcript_review"}]
            row.update(lead_ms=10 * quiet(y), trail_ms=10 * quiet(y[::-1]), duration_s=len(y) / 24000)
            for k in ["lead_ms", "trail_ms"]:
                low, high = self.cfg["quality"][k]
                if not low <= row[k] <= high:
                    row["flags"].append("edges" if k == "lead_ms" and row[k] > 150 else "edge_review")
            try:
                g = guidance(row)
            except ValueError as exc:
                raise Hold("timing_coverage") from exc
            if row["flags"] and not self.cfg.get("stage_candidates"):
                return row, None, None
            if set(row["flags"]) & {"duplicate_audio", "duplicate", "clipping", "noise", "edges"}:
                return row, None, None
            row["training_ready"] = False
            y, levels = normalize(y)
            row.update(levels)
            quant = np.rint(y.astype(float) * 32768).clip(-29204, 29204).astype("<i2")
            sf.write(path, quant, 24000, subtype="PCM_16")
            final = quant.astype(float) / 32768
            row.update(
                rms_db=float(10 * np.log10(np.mean(final**2))), peak_db=float(20 * np.log10(abs(final).max()))
            )
            if row["peak_db"] > -1:
                raise ValueError("Peak limit")
            data = path.read_bytes()
            row["audio_sha256"] = sha(data)
            if row["audio_sha256"] in self.seen["audio_sha256"]:
                raise Hold("duplicate_normalized_audio")
            codes, n = self.codec.encode(path, whole_clip=True)
            arr = codes.numpy().astype("<i2")
            if n != len(y) or arr.shape != (len(g), 8) or not 0 <= arr.min() <= arr.max() < 2048:
                raise ValueError("Codec mismatch")
            row["code_sha256"] = sha(arr.tobytes())
            if row["audit"]:
                recon = np.concatenate(list(self.codec.decode_frames(codes)))[:n]
                wav16 = torchaudio.functional.resample(torch.from_numpy(recon), 24000, 16000).numpy()
                row["ref8_text"], row["ref8_cer"], row["ref8_wer"] = score(self.asr, wav16, row["text"], 1)
            for k in self.seen:
                self.seen[k].add(row[k])
            return row, data, arr
        except Hold as exc:
            row["flags"] = sorted(set(row["flags"] + [str(exc)]))
            return row, None, None
