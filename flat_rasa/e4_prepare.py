"""Stage neutral SYSPIN E4 examples. Extra E3 candidates stay separate until selected."""

import collections
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from streaming_tts.monitoring import normalized

from .e3_speech import DATA, ROOT, panel
from .syspin import quiet, read, sha, write

DOWNLOAD = Path.home() / "Downloads/syspin_hi_f_10h"
OUT = DATA.parent / "syspin-hi-f-10h-e4"
SPEAKER = "syspin_hi_f_spk001"


def fixed(path, data):
    if path.exists():
        assert read(path) == data, path
    else:
        with path.open("x") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)


def clean_audio(src, dest, transform):
    x, sr = sf.read(src, dtype="float32")
    assert sr == 48000 and x.ndim == 1 and np.isfinite(x).all()
    raw = transform(torch.from_numpy(x)).numpy()
    y = np.rint(raw.astype(np.float64) * 32768).clip(-32768, 32767) / 32768
    left, right = (max(0, quiet(z) - 3) * 240 for z in (y, y[::-1]))
    z = y[left : len(y) - right]
    assert len(z) > 240 and max(quiet(z), quiet(z[::-1])) <= 3
    if not dest.exists():
        tmp = dest.with_suffix(".tmp.flac")
        sf.write(tmp, z, 24000, subtype="PCM_16")
        tmp.replace(dest)
    a, rate = sf.read(dest)
    assert rate == 24000 and np.array_equal(a, z)
    return len(x), len(z), left, right, np.max(np.abs(raw)) >= 1


def stage():
    torch.set_num_threads(2)
    transform = torchaudio.transforms.Resample(48000, 24000, lowpass_filter_width=32)
    for sub in ["audio", "validation", "e3-candidates"]:
        (OUT / sub).mkdir(exist_ok=True, parents=True)
    labels = read(DOWNLOAD / "transcripts.json")
    meta = {
        Path(w).stem: (t.strip(), sp, style)
        for w, t, sp, style in (
            line.split("|")
            for line in (DOWNLOAD / "metadata.csv").read_text(encoding="utf-8-sig").splitlines()
        )
    }
    assert set(labels) == set(meta) == {f.stem for f in (DOWNLOAD / "wavs").glob("*.wav")}
    speakers = {SPEAKER: 0}
    for _, sp, style in meta.values():
        if style == "neutral" and sp not in speakers:
            speakers[sp] = len(speakers)
    assert len(speakers) <= 16
    fixed(OUT / "speakers.json", speakers)
    e3 = read(DATA / "source.json")
    prior = {r["clip_id"]: r for r in e3["rows"]}
    val = {k for k, v in prior.items() if v["split"] == "validation"}
    test = read(DATA / "test-reserved.json")
    assert len(val) == 120 and len(set(test)) == 20 and not set(test) & (set(prior) | set(labels))
    fixed(OUT / "validation/test-reserved.json", test)
    panel_keys = [r["clip_id"] for r in panel()]
    fixed(OUT / "validation/panel-ids.json", panel_keys)
    inventory = sorted(set(e3["inventory"]) | {p for a in labels.values() for p in a["phonemes"] if p})
    fixed(OUT / "inventory.json", inventory)
    vocab = {" ": 1, **{p: i + 2 for i, p in enumerate(inventory)}}
    val_text = {normalized(prior[k]["text"]) for k in val} | {
        normalized(labels[k]["transcript"]) for k in val & labels.keys()
    }
    current_text = {normalized(a["transcript"]) for a in labels.values()}
    hashes = set()
    texts = set()
    records = []
    raw_hashes = set()
    extra = sorted(k for k, v in prior.items() if v["split"] == "train" and k not in labels)
    order = sorted(val) + sorted(set(labels) - val, key=lambda k: (k not in panel_keys, k)) + extra
    for j, k in enumerate(order):
        old = prior.get(k)
        a = labels.get(k)
        flags = []
        digest = sha(DOWNLOAD / "wavs" / f"{k}.wav") if a else old["source_sha256"]
        same = old is not None and digest == old["source_sha256"]
        speaker, style = meta[k][1:] if a else (SPEAKER, "neutral")
        dest = OUT / ("validation" if k in val else "audio" if a else "e3-candidates") / (k + ".flac")
        if same:
            src = ROOT / old["audio"]
            if not dest.exists():
                shutil.copyfile(src, dest)
            assert sha(dest) == old["audio_sha256"]
            ns, n, left, right = [
                old[f] for f in ["source_samples", "samples", "lead_removed", "tail_removed"]
            ]
            assert sf.info(dest).frames == n and sf.info(dest).samplerate == 24000
            if "duration or clipping" in old["flags"]:
                flags.append("E3 duration or clipping")
        else:
            assert a and k not in val
            ns, n, left, right, clipped = clean_audio(DOWNLOAD / "wavs" / f"{k}.wav", dest, transform)
            if clipped:
                flags.append("clipping")
        if a:
            assert abs(ns / 48000 - a["duration_s"]) <= 0.005001 and meta[k][0] == a["transcript"].strip()
        if k in val or not a:
            text = old["text"]
            ph = old["phonemes"]
        else:
            text = a["transcript"].strip()
            ph = [p or " " for p in a["phonemes"]] + [" "]
        assert (
            ph[0] != " "
            and not any(x == y == " " for x, y in zip(ph, ph[1:], strict=False))
            and all(p in vocab for p in ph)
        )
        if style != "neutral":
            flags.append("non-neutral")
        if ns > 720000 or n > 360000:
            flags.append("over 15 seconds")
        if a and a.get("phoneme_warning"):
            flags.append("phoneme warning")
        if same and "source phoneme warning" in old["flags"] and ph == old["phonemes"]:
            flags.append("unchanged E3 phoneme warning")
        norm = normalized(text)
        if (
            norm in texts
            or (k not in val and norm in val_text)
            or (not a and k not in val and norm in current_text)
        ):
            flags.append("duplicate sentence")
        pcm, rate = sf.read(dest, dtype="int16")
        assert rate == 24000 and pcm.ndim == 1
        clean = hashlib.sha256(pcm).hexdigest()
        if clean in hashes or digest in raw_hashes:
            flags.append("duplicate audio")
        if k in val:
            assert not flags and same
        part = "review" if flags else "validation" if k in val else "train" if a else "candidate"
        if not flags:
            hashes.add(clean)
            raw_hashes.add(digest)
            texts.add(norm)
        records.append(
            dict(
                clip_id=k,
                split=part,
                domain=(a or old)["domain"],
                speaker=speaker,
                speaker_id=speakers.get(speaker),
                style=style,
                audio=str(dest.relative_to(ROOT)),
                audio_sha256=sha(dest),
                source_sha256=digest,
                source_samples=ns,
                samples=n,
                lead_removed=left,
                tail_removed=right,
                text=text,
                phonemes=ph,
                phone_ids=[vocab[p] for p in ph],
                flags=flags,
                e3_only=not bool(a),
                e3_validation_label_changed=bool(k in val and a and text != a["transcript"]),
                possibly_skipped=bool(a and a.get("possibly_skipped")),
            )
        )
        if (j + 1) % 500 == 0:
            print("staged", j + 1, flush=True)
    valid = [r for r in records if r["split"] == "validation"]
    train = [r for r in records if r["split"] == "train"]
    assert (
        len(valid) == 120
        and set(panel_keys[:15]) <= val
        and set(panel_keys[15:]) <= {r["clip_id"] for r in train}
    )
    trainphones = {p for r in train for p in r["phonemes"]}
    missing = sorted({p for r in valid for p in r["phonemes"]} - trainphones)
    assert not {normalized(r["text"]) for r in train} & val_text
    write(OUT / "validation/e3-validation.json", valid)
    write(OUT / "staged.json", dict(rows=records, inventory=inventory, vocab=vocab))
    summary = dict(
        counts=dict(collections.Counter(r["split"] for r in records)),
        seconds={
            s: sum(r["samples"] for r in records if r["split"] == s) / 24000
            for s in ["train", "candidate", "validation", "review"]
        },
        causes=dict(collections.Counter(f for r in records for f in r["flags"])),
        max_raw_seconds=max(r["source_samples"] for r in records) / 48000,
        missing_validation_phones=missing,
        new_phones=sorted(set(inventory) - set(e3["inventory"])),
        test_sentence_check="pending original test_eval",
        gate_passed=False,
        hours_by_domain={
            s: sum(r["samples"] for r in train if r["domain"] == s) / 86400000
            for s in sorted({r["domain"] for r in train})
        },
    )
    write(OUT / "stage-summary.json", summary)
    with (OUT / "clips.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "clip_id",
                "speaker_id",
                "split",
                "domain",
                "source_seconds",
                "trimmed_seconds",
                "e3_only",
                "flags",
                "text",
            ]
        )
        for r in records:
            w.writerow(
                [
                    r["clip_id"],
                    r["speaker_id"],
                    r["split"],
                    r["domain"],
                    r["source_samples"] / 48000,
                    r["samples"] / 24000,
                    r["e3_only"],
                    "; ".join(r["flags"]),
                    r["text"],
                ]
            )
    print(summary, flush=True)


if __name__ == "__main__":
    stage()
