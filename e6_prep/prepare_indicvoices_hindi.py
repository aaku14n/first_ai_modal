"""Hindi adapter. Source identity, training identity, speaking style and emotion stay separate."""

import io
import math
import re
import unicodedata as ud

from e5_prep.storage import sha
from flat_rasa.e5_punct import parse

from .conditioning import STYLE
from .fetch_indicvoices_hindi import SPEC, native_eligible
from .plan import sentence
from .rules import Hold, nfc


def label(x):
    return " ".join(str(x or "").strip().casefold().replace("_", " ").replace("-", " ").split())


def labels(record):
    raw = label(record.get("style"))
    scenario = label(record.get("scenario"))
    styles = SPEC["scenario_styles"]
    # Neutral describes emotion. It never creates a new model style ID.
    if raw in styles:
        style, origin = styles[raw], "style"
    elif scenario in styles:
        style, origin = styles[scenario], "scenario"
    else:
        style, origin = SPEC["default_style"], "default"
    emotion = label(record.get("emotion"))
    known = emotion in {"neutral", "happy", "sad", "angry", "surprised", "fear", "excited", "calm"}
    return dict(
        style=style,
        style_id=STYLE[style],
        style_origin=origin,
        emotion=emotion if known else SPEC["default_emotion"],
        emotion_origin="emotion" if known else "default",
        intensity=0,
        label_source="source_metadata",
        label_confidence=0.0 if origin == "default" else 1.0,
    )


def words(text):
    if not isinstance(text, str) or not text.strip():
        raise Hold("no_text")
    text = nfc(text.strip())
    if re.search(r"[^ऀ-ॣॱ-ॿ\s,।॥|?!;:.—–…“”‘’'\"()\[\]«»]", text):
        raise Hold("unsupported_text")
    try:
        tokens, marks, dots = parse(text)
    except ValueError as exc:
        raise Hold("no_words") from exc
    if dots or not all(any(ud.category(c).startswith("L") for c in t) for t in tokens):
        raise Hold("uncertain_text")
    return tokens, marks


def metadata(record, shard, offset, deny_texts):
    if label(record.get("lang")) not in {"hi", "hin", "hindi", "hi in", "हिंदी", "हिन्दी"}:
        raise Hold("language")
    sid = str(record.get("speaker_id") if record.get("speaker_id") is not None else "").strip()
    if label(sid) in {"", "none", "unknown", "nan", "null", "na"}:
        raise Hold("missing_speaker")
    try:
        seconds = float(record["duration"])
    except (KeyError, TypeError, ValueError) as error:
        raise Hold("duration") from error
    if not math.isfinite(seconds) or not 2 <= seconds <= 15:
        raise Hold("length")
    raw = record.get("text") or record.get("normalized")
    tokens, marks = words(raw)
    normalized = " ".join(tokens)
    if sentence(normalized) in deny_texts:
        raise Hold("duplicate_text")
    # Never take a different word from another transcript. Only restore unambiguous existing marks.
    for field in ("normalized", "verbatim"):
        alt = record.get(field)
        if alt and alt != raw:
            try:
                other, extra = words(alt)
            except Hold:
                continue
            if other == tokens:
                for n, m in extra.items():
                    if n in marks and marks[n] != m:
                        raise Hold("conflicting_marks")
                    marks[n] = m
    marked = " ".join(w + marks.get(i, "") for i, w in enumerate(tokens))
    if sentence(marked) != sentence(normalized):
        raise Hold("word_drift")
    # Source offsets refer to each supplied audio object. No invented full-episode timestamps.
    source = f"IVHI_{SPEC['revision'][:10]}_{shard:05d}_{offset:07d}"
    gender = {"female": "f", "f": "f", "male": "m", "m": "m", "other": "other"}.get(
        label(record.get("gender")), "unknown"
    )
    row = dict(
        clip_id=source + "_00000000",
        source_id=source,
        start_s=0.0,
        end_s=seconds,
        duration=seconds,
        split="train",
        kind="indicvoices_hi",
        language="hi",
        language_original=record["lang"],
        speaker="indicvoices_hi:" + sid,
        source_speaker_id=sid,
        gender=gender,
        source_fields={
            k: record.get(k)
            for k in (
                "scenario",
                "task_name",
                "style",
                "emotion",
                "gender",
                "age_group",
                "verification_report",
                "recording_id",
                "source_id",
                "verbatim",
                "normalized",
            )
        },
        origin="indicvoices",
        license=SPEC["license"],
        license_ref=SPEC["source"],
        attribution=SPEC["attribution"],
        source_revision=SPEC["revision"],
        source_shard=shard,
        source_row=offset,
        consent="unknown",
        cleared=True,
        separated="no",
        text=marked,
        text_raw=raw,
        text_norm=normalized,
        text_source="asr_single",
        asr={"supplied": raw},
        events=[],
        **labels(record),
    )
    row["audit"] = int(sha(row["clip_id"].encode())[:8], 16) % 10 == 0
    return row


def wav(record, row):
    """Check native quality before resampling. Never upsample a low-rate source to pass."""
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    src = record["audio_filepath"]
    raw = src.get("bytes") if isinstance(src, dict) else None
    if not raw or len(raw) > 16_000_000:
        raise Hold("missing_or_oversize_audio")
    try:
        info = sf.info(io.BytesIO(raw))
        if not native_eligible(info):
            raise Hold("native_format")
        if abs(info.duration - row["duration"]) > 0.025 or not 2 <= info.duration <= 15:
            raise Hold("duration_mismatch")
        y, sr = sf.read(io.BytesIO(raw), dtype="float32")
    except sf.LibsndfileError as error:
        raise Hold("unreadable") from error
    if not np.isfinite(y).all() or not y.any() or y.min() <= -1 or y.max() >= 32767 / 32768:
        raise Hold("clipping_or_silence")
    row.update(native_rate=sr, native_sha256=sha(raw), source_filename=src.get("path"))
    if sr != 24000:
        y = (
            torchaudio.functional.resample(torch.from_numpy(y).cuda(), sr, 24000, lowpass_filter_width=32)
            .cpu()
            .numpy()
        )
    # Conservative energy estimate. A missing noise floor requires review.
    rms = np.sqrt((y[: len(y) // 240 * 240].reshape(-1, 240).astype("float64") ** 2).mean(1))
    voiced = np.flatnonzero(rms >= 0.01)
    if not len(voiced):
        raise Hold("silence")
    quiet = np.flatnonzero(rms < 0.00316)
    floor = float(np.percentile(rms, 10))
    if floor <= 0:
        nz = rms[(rms > 0) & (rms < 0.00316)]
        if len(nz) < 3:
            raise Hold("uncertain_noise_floor")
        floor = float(np.median(nz))
    pause = max(
        (
            len(g)
            for g in np.split(quiet, np.flatnonzero(np.diff(quiet) > 1) + 1)
            if len(g) and g[0] > voiced[0] and g[-1] < voiced[-1]
        ),
        default=0,
    )
    row["checks"] = dict(
        snr=20 * math.log10(float(np.percentile(rms, 95)) / floor),
        max_pause_s=pause * 0.01,
        snr_method="10ms RMS ratio estimate",
    )
    f = io.BytesIO()
    sf.write(f, y, 24000, format="WAV", subtype="PCM_16")
    return f.getvalue()


def prepare(record, row, engine, path):
    from streaming_tts.syspin_frontend import runtime

    raw = wav(record, row)
    try:
        row["phonemes"] = [ud.normalize("NFD", p) for p in runtime(row["text_norm"])]
    except ValueError as error:
        raise Hold("phonemes") from error
    row["ref"] = {"name": row["source_id"], "generation": SPEC["revision"]}
    result, audio, codes = engine.process_clip(row, raw, path)
    if audio is not None:
        result.update(
            text_raw=row["text_raw"],
            text_norm=row["text_norm"],
            sample_rate=24000,
            loudness_gain_db=result["gain_db"],
            duration_s=result["samples"] / 24000,
            overlap=result["overlap_s"] > 0,
            max_pause_s=row["checks"]["max_pause_s"],
            alignment=dict(
                aligner="ctc-v3",
                phone_ends_s=[x / 24000 for x in result["ctc_ends_samples"]],
                loss=result["ctc_loss"],
            ),
            phonemes=result["phoneme_words"],
            codes=dict(store="codes8.npz", key=row["clip_id"], books=8),
            audio="audio/" + row["source_id"] + "/" + row["clip_id"] + ".flac",
        )
        result["asr"]["whisper"] = result.get("audit_text", result["hypothesis"])
    return result, audio, codes
