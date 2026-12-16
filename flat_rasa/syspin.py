"""Prepare an isolated SYSPIN Hindi female dataset for the four-book E2c model."""

import collections
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from .settings import ROOT

SOURCE = Path.home() / "Downloads/raw/syspin_hi_f_5h"
OUT = ROOT / "artifacts/syspin-hi-f-5h"
SEED = 314159


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False))
    temp.replace(path)


def read(path):
    return json.loads(path.read_text())


def metadata(path):
    result = {}
    for line in (path / "metadata.csv").read_text(encoding="utf-8-sig").splitlines():
        wav, text, speaker, style = line.split("|")
        k = Path(wav).stem
        assert wav == f"wavs/{k}.wav" and k.startswith("IISc_SYSPINProject_hi_f_")
        assert k not in result and text.strip() and (speaker, style) == ("syspin_hi_f_spk001", "neutral")
        result[k] = text.strip()
    assert set(result) == {f.stem for f in (path / "wavs").glob("*.wav")}
    return result


def quiet(x):
    a = x[: len(x) // 240 * 240].reshape(-1, 240)
    active = np.flatnonzero((np.mean(a * a, axis=1) >= 1e-5) | (np.abs(a).max(axis=1) >= 0.02))
    if not len(active):
        raise ValueError("No audible signal")
    return int(active[0])


def prepare():
    from streaming_tts.monitoring import normalized

    torch.set_num_threads(2)
    (OUT / "audio").mkdir(parents=True, exist_ok=True)
    t = metadata(SOURCE)
    labels = read(SOURCE / "transcripts.json")
    held = metadata(SOURCE / "test_eval")
    assert len(t) == 2154 and set(t) == set(labels) and len(held) == 40 and not set(t) & set(held)
    test_texts = {normalized(v) for v in held.values()}
    seen = {sha(SOURCE / "test_eval/wavs" / (k + ".wav")) for k in held}
    resample = torchaudio.transforms.Resample(48000, 24000, lowpass_filter_width=32)
    rows = []
    texts = set()
    seen_clean = set()
    for k, text in t.items():
        a = labels[k]
        assert a["transcript"].strip() == text
        ph = a["phonemes"]
        assert ph and ph[0] and ph[-1] and all(isinstance(p, str) and p == p.strip() and p != "." for p in ph)
        assert all(p or q for p, q in zip(ph, ph[1:], strict=False))
        source = SOURCE / "wavs" / (k + ".wav")
        raw_hash = sha(source)
        x, sr = sf.read(source, dtype="float32")
        assert sr == 48000 and x.ndim == 1 and np.isfinite(x).all()
        assert abs(len(x) / sr - a["duration_s"]) < 0.002
        raw = resample(torch.from_numpy(x)).numpy()
        # Apply the same edge detector to the exact PCM values written to disk.
        y = np.rint(raw.astype(np.float64) * 32768).clip(-32768, 32767) / 32768
        left, right = (max(0, quiet(z) - 3) * 240 for z in [y, y[::-1]])
        trimmed = y[left : len(y) - right]
        assert len(trimmed) > 240
        path = OUT / "audio" / (k + ".flac")
        tmp = path.with_suffix(".tmp.flac")
        sf.write(tmp, trimmed, 24000, subtype="PCM_16")
        tmp.replace(path)
        z, rate = sf.read(path)
        assert len(z) == len(trimmed) and rate == 24000
        edges = [quiet(z), quiet(z[::-1])]
        assert max(edges) <= 3
        clean_hash = sha(path)
        flags = []
        if a.get("phoneme_warning"):
            flags.append("source phoneme warning")
        if raw_hash in seen or clean_hash in seen_clean:
            flags.append("duplicate audio")
        if normalized(text) in texts | test_texts:
            flags.append("duplicate text")
        if len(z) > 360000 or np.max(np.abs(raw)) >= 1:
            flags.append("duration or clipping")
        if not flags:
            seen.add(raw_hash)
            seen_clean.add(clean_hash)
            texts.add(normalized(text))
        rows.append(
            dict(
                clip_id=k,
                domain=a["domain"],
                text=text,
                phonemes=[p or " " for p in ph] + [" "],
                audio=str(path.relative_to(ROOT)),
                source_sha256=raw_hash,
                audio_sha256=clean_hash,
                samples=len(z),
                source_samples=len(x),
                lead_removed=left,
                tail_removed=right,
                quiet_left_ms=10 * edges[0],
                quiet_right_ms=10 * edges[1],
                flags=flags,
                split="review" if flags else "train",
            )
        )
        if len(rows) % 400 == 0:
            print("Checked", len(rows), flush=True)
    split_rows(rows, held)


def split_rows(rows, held):
    from streaming_tts.monitoring import normalized

    candidates = [r for r in rows if not r["flags"]]
    for r in candidates:
        r["split"] = "train"
    assert len(candidates) == len({normalized(r["text"]) for r in candidates}) == 2133
    assert not {normalized(r["text"]) for r in candidates} & {normalized(t) for t in held.values()}
    test = random.Random(SEED).sample(sorted(held), 20)
    write(OUT / "test-reserved.json", test)
    count = len(candidates) - 120
    rng = random.Random(SEED)
    for _ in range(100):
        rng.shuffle(candidates)
        vocab = {p for r in candidates[:count] for p in r["phonemes"]}
        if all(set(r["phonemes"]) <= vocab for r in candidates[count:]):
            break
    else:
        raise ValueError("Validation vocabulary is incomplete")
    for r in candidates[count:]:
        r["split"] = "validation"
    summary = dict(
        source_clips=len(rows),
        source_hours=sum(r["source_samples"] for r in rows) / 48000 / 3600,
        trimmed_hours=sum(r["samples"] for r in rows) / 24000 / 3600,
        used_hours=sum(r["samples"] for r in candidates) / 24000 / 3600,
        trimmed_clips=sum(bool(r["lead_removed"] or r["tail_removed"]) for r in rows),
        splits=dict(collections.Counter(r["split"] for r in rows)),
        validation_minutes=sum(r["samples"] for r in candidates[count:]) / 24000 / 60,
        test_reserved=len(test),
        test_unused=len(held) - len(test),
        flags=dict(collections.Counter(f for r in rows for f in r["flags"])),
        max_quiet_ms=max(max(r["quiet_left_ms"], r["quiet_right_ms"]) for r in rows),
        train_hours=sum(r["samples"] for r in candidates[:count]) / 24000 / 3600,
        tokens=len(vocab),
        source_credit="SYSPIN TTS Corpus, Indian Institute of Science, Bengaluru",
    )
    write(OUT / "summary.json", summary)
    write(OUT / "source.json", dict(rows=rows, inventory=sorted(vocab - {" "})))
    write(OUT / "display.json", {r["clip_id"]: r["text"] for r in candidates})
    with (OUT / "phones.jsonl").open("w") as f:
        for r in candidates:
            print(json.dumps({k: r[k] for k in ["clip_id", "split", "phonemes"]}, ensure_ascii=False), file=f)
    with (OUT / "audio-check.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_id",
                "domain",
                "split",
                "original_seconds",
                "trimmed_seconds",
                "left_trim_ms",
                "right_trim_ms",
                "quiet_left_ms",
                "quiet_right_ms",
                "flags",
                "text",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["clip_id"],
                    r["domain"],
                    r["split"],
                    r["source_samples"] / 48000,
                    r["samples"] / 24000,
                    r["lead_removed"] / 24,
                    r["tail_removed"] / 24,
                    r["quiet_left_ms"],
                    r["quiet_right_ms"],
                    ", ".join(r["flags"]),
                    r["text"],
                ]
            )
    print(summary)


if __name__ == "__main__":
    prepare()
