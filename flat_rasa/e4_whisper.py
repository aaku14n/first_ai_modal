"""Audit raw Hindi labels in the local speech recognition environment."""

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from .e3_speech import ROOT

OUT = ROOT / "artifacts/syspin-hi-f-10h-e4"
RUN = OUT / "combined"
DOWNLOAD = Path.home() / "Downloads/syspin_hi_f_10h"
SMALL = DOWNLOAD.with_name("syspin_hi_f_5h")
EXTRA = DOWNLOAD.with_name("syspin_hi_f_extra_2h")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(x, ensure_ascii=False))
    temp.replace(p)


def fixed(p, x):
    if p.exists():
        assert read(p) == x
    else:
        write(p, x)


def speech_samples(path):
    """Supply 16 kHz mono samples to Whisper, bypassing version-sensitive file opening."""
    import soundfile as sf
    import torch
    import torchaudio

    samples, rate = sf.read(path, dtype="float32")
    if (
        samples.ndim != 1
        or rate not in (48000, 24000, 16000)
        or not len(samples)
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Expected finite mono speech samples")
    if rate != 16000:
        samples = torchaudio.functional.resample(
            torch.from_numpy(samples), rate, 16000, lowpass_filter_width=32
        ).numpy()
    return np.ascontiguousarray(samples, dtype=np.float32)


def whisper(asr=None, raw_dir=None):
    from .e2_score import errors, load_asr

    rows = read(RUN / "source.json")["rows"]
    panel = random.Random(314159).sample(
        sorted([r for r in rows if r["split"] == "train"], key=lambda r: r["clip_id"]), 300
    )
    fixed(RUN / "whisper-panel.json", [r["clip_id"] for r in panel])
    if (RUN / "whisper-10pct.json").exists():
        names = read(RUN / "whisper-10pct.json")
        train = {r["clip_id"]: r for r in rows if r["split"] == "train"}
        assert names[:300] == [r["clip_id"] for r in panel]
        assert len(names) == len(set(names)) == (len(train) + 9) // 10
        panel = [train[k] for k in names]
    out = RUN / "whisper"
    out.mkdir(exist_ok=True)
    if asr is None:
        asr = load_asr()
    results = []
    for r in panel:
        k = r["clip_id"]
        folder = EXTRA if r.get("extra_2h") else SMALL if r["e3_only"] else DOWNLOAD
        p = folder / "wavs" / (k + ".wav")
        if raw_dir is not None:
            p = raw_dir / (k + ".wav")
        assert sha(p) == r["source_sha256"]
        cache = out / (k + ".json")
        if not cache.exists():
            segments, _ = asr.transcribe(
                speech_samples(p) if raw_dir is not None else str(p),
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
            hypothesis = " ".join(s.text.strip() for s in segments).strip()
            stats = errors(r["text"], hypothesis)
            cer = 100 * stats["character_edits"] / stats["characters"]
            write(
                cache,
                dict(
                    clip_id=k,
                    sha256=r["source_sha256"],
                    source=str(p),
                    expected=r["text"],
                    recognized=hypothesis,
                    cer_pct=cer,
                    wer_pct=100 * stats["word_edits"] / stats["words"],
                    flag=cer > 30,
                    **stats,
                ),
            )
        item = read(cache)
        assert item["sha256"] == r["source_sha256"] and item["expected"] == r["text"]
        results.append(item)
        if len(results) % 10 == 0 or len(results) in (1, len(panel)):
            temp = RUN / "whisper-results.tmp"
            with temp.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(item))
                writer.writeheader()
                writer.writerows(results)
            temp.replace(RUN / "whisper-results.csv")
            summary = dict(
                scored=len(results),
                total=len(panel),
                mean_wer=float(np.mean([t["wer_pct"] for t in results])),
                flagged=sum(t["flag"] for t in results),
                mean_capped_cer=float(np.mean([min(100, t["cer_pct"]) for t in results])),
                median_cer=float(np.median([t["cer_pct"] for t in results])),
            )
            write(RUN / "whisper-progress.json", summary)
            print(summary, flush=True)


if __name__ == "__main__":
    whisper()
