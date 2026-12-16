"""Self-contained internal handoff with only the held E4 recordings."""

import csv, io, json, hashlib, zipfile, os, re
from html import escape
from collections import Counter
import numpy as np
import soundfile as sf
from .e4_starts import D, Q, read, sha


def csvdata(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode("utf-8-sig")


def main():
    os.umask(0o077)
    split = read(Q / "proposed-split.json")
    hold = set(split["hold"])
    assert len(hold) == 445 and hold.isdisjoint(split["train"] + split["validation"] + split["test"])
    with (Q / "checks.csv").open(encoding="utf-8-sig") as f:
        checks = {r["clip_id"]: r for r in csv.DictReader(f)}
    rows = {r["clip_id"]: r for r in read(D / "source.json")["rows"]}
    dest = D.parent / "E4-Batch1-445-review.zip"
    tmp = dest.with_suffix(".partial")
    records = []
    answers = []
    phones = {}
    audio = []
    hashes = {}
    count = Counter()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z:
        for k in sorted(
            hold,
            key=lambda k: (not k.endswith(("BOOK_03039", "GENE_00750")), -float(checks[k]["onset_ms"]), k),
        ):
            r = rows[k]
            c = checks[k]
            assert re.fullmatch("[a-zA-Z0-9_]+", k) and r["split"] == "train" and r["text"].strip()
            from pathlib import Path

            assert sha(Path(r["audio"])) == r["audio_sha256"]
            pcm, sr = sf.read(r["audio"], dtype="int16")
            assert sr == 24000 and len(pcm) == r["samples"] and pcm.ndim == 1
            name = "wav/" + k + ".wav"
            f = io.BytesIO()
            sf.write(f, pcm, sr, format="WAV", subtype="PCM_16")
            wav = f.getvalue()
            z.writestr(name, wav)
            hashes[name] = hashlib.sha256(wav).hexdigest()
            count[c["decision"]] += 1
            records.append(
                dict(
                    clip_id=k,
                    file=name,
                    transcript_hi=r["text"],
                    seconds=round(len(pcm) / sr, 6),
                    reason=c["decision"],
                    first_phone=c["first_phone"],
                    first_label_ms=c["ctc_first_ms"],
                    sustained_ms=c["onset_ms"],
                    burst_span_ms=c["burst_span_ms"],
                    sha256=hashes[name],
                )
            )
            answers.append(
                dict(clip_id=k, decision="", first_speech_ms="", cut_ms="", corrected_transcript="", notes="")
            )
            phones[k] = dict(transcript=r["text"], phonemes=r["phonemes"])
            audio.append(
                f'<article><h2>{k.split("_f_")[-1]}</h2><p lang="hi">{escape(r["text"])}</p><small>{c["decision"]} · First label {c["ctc_first_ms"]} ms · Sustained sound {c["onset_ms"]} ms</small><br><audio controls preload="none" src="{name}"></audio></article>'
            )
        reasons = dict(
            early_or_equal_phone="The first phoneme was detected at or before sustained energy. Protect a soft onset.",
            cut_in_burst="The 50 ms lead would place the edit inside a burst.",
            burst_too_long="Early energy spans at least 100 ms. It may contain speech.",
            earlier_acoustic_label="The acoustic model detected an earlier sound.",
            onset_before_cut="The proposed cut comes after sustained energy begins.",
        )
        guide = """# E4 Batch 1 • Hindi onset review

These 445 SYSPIN clips (1 h 1 min 22 s) are set aside for possible recovery in the next run. The concern is the time before the first spoken sound. A delayed energy reading alone does not establish a problem with the transcript or the speaker.

## Review workflow

1. Extract the ZIP. Open **listen.html** in a browser or play the WAVs directly. Start with BOOK_03039 and GENE_00750. The remaining clips are sorted by decreasing delay.
2. Compare the first word with **transcripts.csv**. Listen carefully for faint consonants, nasals, breath and background clicks. All times are milliseconds from the beginning of the supplied file. These are the exact pre-fix E4 working samples in mono 24 kHz PCM16 WAV format. The 48 kHz download has different offsets.
3. In **review.csv**, enter keep, trim, uncertain or reject. Mark the first speech and proposed cut in milliseconds. Retain 50 ms before the earliest verified speech. Leave disputed cuts blank. Add a reason and correct the text only if a mismatch is audible.
4. For a proposed trim, listen before and after. Confirm the first consonant survives. Aim for sustained sound within 150 ms without cutting speech. Keep the end, internal pauses, sample rate, gain and clip ID unchanged.
5. Return the completed sheet and any edited WAVs separately under the original filenames. Keep the originals. The training team will verify the cuts, shift timing labels and regenerate Mimi codes before any later inclusion.

## Reading the checks

The first label is the first nonblank CTC emission on a 10 ms grid. Sustained sound means three consecutive 10 ms windows at or above −40 dBFS. Neither measure is a guaranteed word boundary. A single reason is shown per clip. The base phonemes and space tokens are included in **transcripts.json**.

"""
        guide += "\n".join(f"- **{reason} ({n})** — {reasons[reason]}" for reason, n in count.most_common())
        guide += "\n\nBOOK_03039 has a first label at 540 ms and sustained sound at 560 ms. GENE_00750 has corresponding times of 270 ms and 280 ms. Both are uncut in this archive.\n"
        z.writestr("README.md", guide)
        z.writestr("transcripts.csv", csvdata(records))
        z.writestr("review.csv", csvdata(answers))
        z.writestr("transcripts.json", json.dumps(phones, ensure_ascii=False, indent=2))
        z.writestr(
            "listen.html",
            '<!doctype html><meta charset="utf-8"><title>E4 • Hindi starts</title><style>body{max-width:800px;margin:4% auto;font:17px/1.6 system-ui;color:#183348;background:#f4f7fa}article{padding:18px 24px;margin:13px 0;background:white}h2{font-size:16px;color:#006658;margin:0}audio{width:100%}small{color:#4f6274}p{font-size:20px}</style><h1>Batch 1 · 445 Hindi starts</h1>Search by clip ID or Hindi text with Ctrl+F or ⌘F. Record decisions in review.csv.'
            + "".join(audio),
        )
    with zipfile.ZipFile(tmp) as z:
        assert len(z.namelist()) == 450 and z.testzip() is None
        t = json.loads(z.read("transcripts.json"))
        assert set(t) == hold
        entries = list(csv.DictReader(io.StringIO(z.read("transcripts.csv").decode("utf-8-sig"))))
        assert {r["clip_id"] for r in entries} == hold
        for row in entries:
            k = row["clip_id"]
            wav = z.read(row["file"])
            assert row["transcript_hi"] == t[k]["transcript"] == rows[k]["text"]
            assert hashlib.sha256(wav).hexdigest() == row["sha256"]
            assert np.array_equal(
                sf.read(io.BytesIO(wav), dtype="int16")[0], sf.read(rows[k]["audio"], dtype="int16")[0]
            )
    tmp.replace(dest)
    print(dest, dest.stat().st_size, len(entries), sha(dest))


if __name__ == "__main__":
    main()
