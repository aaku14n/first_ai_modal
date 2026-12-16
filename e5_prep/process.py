"""Batch-1 artifact reuse and inference-only preprocessing for additional SYSPIN audio."""

import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F

from flat_rasa.e4_ctc import features
from flat_rasa.e4_filter import classify
from flat_rasa.e4_gaps import guidance, measurements, protect, split_spans
from flat_rasa.e4_prepare import clean_audio
from flat_rasa.e4_starts import choose, net_for, shifted
from flat_rasa.syspin_features import groups
from phoneme_targets import segment
from scratch_align_grid import path_for
from streaming_tts.codec import MimiCodec

from .storage import sha

BASE = Path("artifacts/syspin-hi-f-10h-e4")
D = BASE / "combined"
B = D / "batch1"
MIMI = Path("artifacts/mimi/receipt.json")


def read(p):
    return json.loads(p.read_text())


def validate(row, a):
    if (
        a.shape != ((row["samples"] + 1919) // 1920, 8)
        or not np.issubdtype(a.dtype, np.integer)
        or not (0 <= a.min() and a.max() < 2048)
    ):
        raise ValueError("Invalid Mimi codes")
    if row["split"] == "train":
        ends = row["ctc_ends_samples"]
        if ends[-1] != row["samples"] or min(np.diff([0] + ends)) <= 0:
            raise ValueError("Invalid phone timeline")
        grid = guidance(groups(row["phonemes"]), ends, row["gaps"])
        if grid.shape != (len(a), len(row["phone_ids"])) or not torch.equal(
            grid.sum(0) > 0, torch.tensor(row["phone_ids"]) != 1
        ):
            raise ValueError("Invalid timing target coverage")


def pcm_digest(y):
    return sha(np.rint(y.astype(np.float64) * 32768).clip(-32768, 32767).astype("<i2").tobytes())


def previous():
    data = read(B / "source.json")
    verified = read(B / "codes-verified.json")
    if verified["source"] != sha((B / "source.json").read_bytes()) or verified["eight"] != sha(
        (B / "staged8.npz").read_bytes()
    ):
        raise ValueError("E4 manifest or codes changed")
    align = read(B / "sentence-ctc.json")
    gaps = read(B / "gap-review/gaps.json")
    if align["source"] != verified["source"] or gaps["alignment"] != sha(
        (B / "sentence-ctc.json").read_bytes()
    ):
        raise ValueError("Stale timing data")
    times = {r["clip_id"]: r for r in align["rows"]}
    rows = []
    for orig in data["rows"]:
        k = orig["clip_id"]
        r = {
            f: orig[f]
            for f in (
                "clip_id",
                "speaker",
                "speaker_id",
                "style",
                "split",
                "text",
                "samples",
                "source_sha256",
                "audio_sha256",
                "phonemes",
                "phone_ids",
            )
        }
        if r["split"] == "train":
            t = times[k]
            if t["audio_sha256"] != r["audio_sha256"] or t["phones"] != groups(r["phonemes"]):
                raise ValueError("Mismatched E4 timing source")
            r.update(ctc_ends_samples=t["ctc_ends_samples"], ctc_peaks=t["ctc_peaks"], gaps=gaps["gaps"][k])
        elif r["split"] != "validation":
            raise ValueError("Unexpected split")
        rows.append((r, Path(orig["audio"])))
    if len(rows) != 4655 or len(times) != 4535:
        raise ValueError("Incomplete E4 split")
    return rows, data["vocab"], data["speaker_map"], verified["codec"]


class Review(Exception):
    """Known data issue. Infrastructure and model errors must abort the section instead."""


class Processor:
    def __init__(self, device, assets, config):
        self.device = device
        self.vocab = config["vocab"]
        self.median = config["ctc_median"]
        state = torch.load(assets / "aligner.pt", map_location="cpu", weights_only=True)
        self.inventory = state["inventory"]
        self.net = net_for(state).to(device)
        self.codec = MimiCodec(assets / "receipt.json", device=device, codebooks=8)
        if self.codec.identity != config["codec"]:
            raise ValueError("Codec mismatch")
        self.transform = torchaudio.transforms.Resample(48000, 24000, lowpass_filter_width=32)

    @torch.inference_mode()
    def process(self, entry, raw, work, seen):
        if len(raw) > 8 * 1024**2:
            raise Review("oversize")
        digest = sha(raw)
        if digest in seen["source"]:
            raise Review("duplicate_source")
        try:
            info = sf.info(io.BytesIO(raw))
        except sf.LibsndfileError as err:
            raise Review("invalid_wav") from err
        if info.format != "WAV" or info.samplerate != 48000 or info.channels != 1:
            raise Review("audio_format")
        if info.frames > 720000:
            raise Review("over_15_seconds")
        if info.frames < 4800:
            raise Review("under_100_ms")
        src = work / "input.wav"
        path = work / "clean.flac"
        src.write_bytes(raw)
        try:
            n, total, lead, tail, clipped = clean_audio(src, path, self.transform)
        except (AssertionError, sf.LibsndfileError) as exc:
            raise Review("invalid_or_silent") from exc
        if n != info.frames or total < 2400:
            raise Review("short_or_incomplete")
        y, sr = sf.read(path)
        gaps, _, onset = measurements(y)
        if onset is None:
            raise Review("missing_onset")
        words = groups(entry["phonemes"])
        if not words or [p for w in words for p in [*w, " "]] != entry["phonemes"]:
            raise Review("phone_structure")
        record = dict(audio=str(path), audio_sha256=sha(path.read_bytes()), phones=words)
        try:
            (_, x, ids) = features([record], self.inventory)[0][0]
        except (AssertionError, KeyError) as err:
            raise Review("incompatible_phones") from err
        logp = (
            self.net(F.pad(x.T[None].to(self.device), (0, 8)))[0, :, : len(x)].T.float().log_softmax(-1).cpu()
        )
        loss = float(F.ctc_loss(logp[:, None], ids, [len(x)], [len(ids)]))
        if not np.isfinite(loss):
            raise Review("nonfinite_ctc")
        try:
            ticks, peaks = segment(logp.numpy(), ids.numpy())
        except (ValueError, AssertionError) as err:
            raise Review("failed_alignment") from err
        ends = [min(int(t) * 240, total) for t in np.cumsum(ticks)]
        gaps = protect(ends, gaps)
        cut = 0
        if onset > 3600:
            first = int(path_for(logp.numpy(), ids.numpy(), raw=True)[0][0]) * 240
            early = bool((logp[: first // 240].argmax(-1) != 0).any())
            if (
                choose(y, onset, first, ends[0], early) != "candidate"
                or first - onset > 1200
                or any(a <= first < b for a, b in gaps)
            ):
                raise Review("uncertain_start")
            try:
                ends, gaps = shifted(ends, gaps, first)
            except (ValueError, AssertionError) as err:
                raise Review("unsafe_trim") from err
            cut = first - 1200
            y = y[cut:]
            next_onset = measurements(y)[2]
            if next_onset is None or next_onset > 3600:
                raise Review("late_after_trim")
            sf.write(path, y, 24000, subtype="PCM_16")
        spans = split_spans(ends, gaps)
        flags = classify(
            np.diff([0] + ends), loss, self.median, max(sum(b - a for a, b in group) for group in spans)
        )
        failed = [k for k, v in flags.items() if v]
        if failed:
            raise Review(",".join(failed))
        pcm = pcm_digest(y)
        audio = path.read_bytes()
        if pcm in seen["pcm"] or sha(audio) in seen["audio"]:
            raise Review("duplicate_audio")
        codes, count = self.codec.encode(path, whole_clip=True)
        if count != len(y):
            raise ValueError("Codec lost samples")
        a = codes.numpy().astype(np.int16)
        row = {k: entry[k] for k in ("clip_id", "speaker", "speaker_id", "style", "text", "phonemes")}
        row.update(
            split="train",
            source_sha256=digest,
            audio_sha256=sha(audio),
            pcm_sha256=pcm,
            samples=len(y),
            lead_removed=lead + cut,
            tail_removed=tail,
            clipping_warning=bool(clipped),
            phone_ids=[self.vocab[p] for p in entry["phonemes"]],
            ctc_ends_samples=ends,
            ctc_peaks=peaks,
            gaps=gaps,
            ctc_loss=loss,
        )
        validate(row, a)
        return row, a, audio
