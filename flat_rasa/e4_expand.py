"""Consolidate the verified E4 sources. Keep isolated data products for each snapshot."""

import argparse
import csv
import hashlib

import soundfile as sf
import torch
import torchaudio

from streaming_tts.monitoring import normalized

from .e4_prepare import DOWNLOAD, OUT, ROOT, SPEAKER, clean_audio, fixed, read, sha
from .e4_reconcile import metadata
from .e4_stage import HERE, align

RUN = OUT / "combined"
EXTRA = DOWNLOAD.with_name("syspin_hi_f_extra_2h")
SMALL = DOWNLOAD.with_name("syspin_hi_f_5h")
AUDIT = OUT / "extra-2h-audit"


def expand():
    torch.set_num_threads(2)
    data = read(HERE / "source.json")
    audit = read(AUDIT / "summary.json")
    assert audit["prior_hash"] == sha(HERE / "source.json") and audit["extra_hash"] == sha(
        EXTRA / "transcripts.json"
    )
    rows = data["rows"]
    labels = read(EXTRA / "transcripts.json")
    meta = metadata(EXTRA)
    folder = RUN / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    resample = torchaudio.transforms.Resample(48000, 24000, lowpass_filter_width=32)
    with (AUDIT / "clips.csv").open(encoding="utf-8-sig") as f:
        checks = list(csv.DictReader(f))
    assert len(checks) == 785 and set(meta) == set(labels) == {r["clip_id"] for r in checks}
    for r in checks:
        if r["status"] != "candidate":
            assert r["flags"] == "over 15 seconds"
            continue
        k = r["clip_id"]
        a = labels[k]
        src = EXTRA / "wavs" / f"{k}.wav"
        dest = folder / f"{k}.flac"
        assert sha(src) == r["source_sha256"] and meta[k] == a["transcript"].strip()
        ns, n, lead, t, clip = clean_audio(src, dest, resample)
        assert not clip and ns == int(r["source_samples"]) <= 720000 and n == int(r["samples"]) <= 360000
        assert hashlib.sha256(sf.read(dest, dtype="int16")[0]).hexdigest() == r["pcm_sha256"]
        ph = [p or " " for p in a["phonemes"]] + [" "]
        rows.append(
            dict(
                clip_id=k,
                split="train",
                domain=a["domain"],
                speaker=SPEAKER,
                speaker_id=0,
                style="neutral",
                audio=str(dest.relative_to(ROOT)),
                audio_sha256=sha(dest),
                source_sha256=r["source_sha256"],
                source_samples=ns,
                samples=n,
                lead_removed=lead,
                tail_removed=t,
                text=meta[k],
                phonemes=ph,
                phone_ids=[data["vocab"][p] for p in ph],
                flags=[],
                extra_2h=True,
                e3_only=False,
                e3_validation_label_changed=False,
                possibly_skipped=False,
            )
        )
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "validation"]
    assert val == read(OUT / "validation/e3-validation.json")
    test = metadata(SMALL / "test_eval")
    assert set(data["test_ids"]) <= test.keys() and len(data["test_ids"]) == 20
    assert len(train) == 5014 and len(val) == 120
    for field in ("clip_id", "audio_sha256", "source_sha256"):
        assert len(set(r[field] for r in train + val)) == len(train + val)
    assert test.keys().isdisjoint(r["clip_id"] for r in train + val)
    texts = {normalized(r["text"]) for r in train}
    assert len(texts) == len(train) and texts.isdisjoint(normalized(r["text"]) for r in val)
    assert texts.isdisjoint(normalized(t) for t in test.values())
    assert data["inventory"] == read(OUT / "inventory.json") and data["speaker_map"] == {SPEAKER: 0}
    data.update(source_sha256=sha(HERE / "source.json"), extra_sha256=audit["extra_hash"])
    fixed(RUN / "source.json", data)
    print(len(train), len(val), sum(r["samples"] for r in train) / 24000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["expand", "align", "encode"])
    task = parser.parse_args().task
    if task == "expand":
        expand()
    if task == "align":
        align(RUN, 5014)
    if task == "encode":
        from .e4_encode import encode

        encode(RUN / "source.json", RUN)
