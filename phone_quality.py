"""Audit phone labels before either arm of the matched pilot can update weights."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

MIN_PEAK = 0.5
TICKS_PER_FRAME = 8
PILOT = Path("artifacts/live/rasa-neutral-phones/phone-timing-100")


def inspect_words(row):
    """Reject malformed labels rather than truncating missing phones or guessing peaks."""
    words = row["text"].split()
    if not words or sum(row["word_frames"]) != row["frames"]:
        raise ValueError("Sentence duration mismatch")
    for i, (word, frames, phones, ticks, peaks) in enumerate(
        zip(words, row["word_frames"], row["phones"], row["phone_ticks"], row["phone_peaks"], strict=True),
        1,
    ):
        if type(frames) is not int or frames < 1 or not phones or len(phones) != len(ticks):
            raise ValueError("Invalid phone or frame counts")
        if any(type(d) is not int or d < 1 for d in ticks) or sum(ticks) != frames * TICKS_PER_FRAME:
            raise ValueError("Word duration mismatch")
        if len(phones) != len(peaks) or any(
            type(q) not in (float, int) or not math.isfinite(q) or not 0 <= q <= 1 for q in peaks
        ):
            raise ValueError("Invalid or missing peak")
        weak = [f"{j}:{p}" for j, (p, q) in enumerate(zip(phones, peaks, strict=True), 1) if q < MIN_PEAK]
        yield dict(clip=row["clip_id"], split=row["split"], word_index=i, word=word, frames=frames,
                   ticks=sum(ticks), minimum_peak=min(peaks), weak_phones=" ".join(weak),
                   weak_count=len(weak), word_pass=not weak)


def export_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def audit(root):
    source = (root / "manifest.json").read_bytes()
    data = json.loads(source)
    if data["alignment"]["tick_ms"] != 10:
        raise ValueError("Expected 10 ms ticks")
    keep, clips, words = [], [], []
    for r in data["rows"]:
        if r["split"] not in ("train", "validation"):
            raise ValueError("Unexpected split")
        try:
            checks = list(inspect_words(r))
            if np.load(r["codes"], allow_pickle=False, mmap_mode="r").shape != (r["frames"], 8):
                raise ValueError("Codec frame mismatch")
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"Invalid alignment in {r['clip_id']}: {error}") from error
        words.extend(checks)
        bad = [x for x in checks if not x["word_pass"]]
        action = "validation" if r["split"] == "validation" else "exclude" if bad else "train"
        if action != "exclude":
            keep.append(r)
        clips.append(dict(clip=r["clip_id"], split=r["split"], action=action, words=len(checks),
                          passing_words=len(checks)-len(bad), minimum_peak=min(x["minimum_peak"] for x in checks),
                          weak_phones=sum(x["weak_count"] for x in bad),
                          review_words=" | ".join(f"{x['word_index']} {x['word']}" for x in bad)))
    out = root / "peak-0.5"
    out.mkdir(exist_ok=True)
    export_csv(out / "clip-review.csv", clips)
    export_csv(out / "word-review.csv", words)
    selected = sum(c["action"] == "train" for c in clips)
    filtered = dict(data, rows=keep, quality=dict(minimum_peak=MIN_PEAK, training_clips=selected,
                    source_sha256=hashlib.sha256(source).hexdigest(), validation_filtered=False))
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(filtered, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(out / "manifest.json")
    return out, filtered


def training_input(root):
    out, data = audit(root)
    if data["quality"]["training_clips"] == 0:
        raise ValueError("No eligible training clips at minimum peak 0.5. See " + str(out / "clip-review.csv"))
    return out, data


if __name__ == "__main__":
    folder, manifest = audit(PILOT)
    print(folder, manifest["quality"]["training_clips"], "eligible training clips")
