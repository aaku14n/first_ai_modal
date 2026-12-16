"""Reconcile restored SYSPIN audio with E4. No changes to model inputs or the held-out split."""

import collections
import csv
from pathlib import Path

import soundfile as sf

from streaming_tts.monitoring import normalized

from .e4_prepare import DATA, DOWNLOAD, OUT, ROOT, SPEAKER, fixed, read, sha, write


def metadata(d, name="metadata.csv"):
    rows = {}
    for line in (d / name).read_text(encoding="utf-8-sig").splitlines():
        filename, text, speaker, style = line.split("|")
        key = Path(filename).stem
        assert key not in rows and filename == f"wavs/{key}.wav"
        assert text.strip() and speaker == SPEAKER and style == "neutral"
        rows[key] = text.strip()
    assert set(rows) == {f.stem for f in (d / "wavs").glob("*.wav")}
    return rows


def audit():
    source = DOWNLOAD.with_name("syspin_hi_f_5h")
    rows = read(OUT / "staged.json")["rows"]
    base = read(DATA / "source.json")["rows"]
    prior = {r["clip_id"]: r for r in base}
    small = read(source / "transcripts.json")
    main = metadata(source)
    large = read(DOWNLOAD / "transcripts.json")
    large_sha = read(OUT / "download-hashes.json")
    assert set(main) == set(small) == set(prior)
    assert set(large) == set(large_sha)
    reserve = set(read(DATA / "test-reserved.json"))
    test = source / "test_eval"
    held = metadata(test)
    assert set(held) == set(metadata(test, "metadata_phonemes.csv"))
    assert len(reserve) == 20 and reserve <= set(held)
    assert set(held).isdisjoint(set(main) | set(large))
    held_hash = set()
    for key in held:
        f = test / "wavs" / f"{key}.wav"
        header = sf.info(f)
        assert header.samplerate == 48000 and header.channels == 1 and header.frames > 0
        held_hash.add(sha(f))
    held_text = {normalized(t) for t in held.values()}
    val = {r["clip_id"] for r in rows if r["split"] == "validation"}
    val_text = {normalized(r["text"]) for r in rows if r["split"] == "validation"}
    assert len(val) == 120 and val <= main.keys()
    assert val_text.isdisjoint(held_text)
    split = {r["clip_id"]: r["split"] for r in rows}
    extra = set(small) - set(large)
    by_id = {r["clip_id"]: r for r in rows}
    details = []
    for i, key in enumerate(sorted(main)):
        f = source / "wavs" / f"{key}.wav"
        row = prior[key]
        assert sha(f) == row["source_sha256"], key
        assert small[key]["transcript"].strip() == main[key] == row["text"]
        assert [p or " " for p in small[key]["phonemes"]] + [" "] == row["phonemes"]
        if key in large:
            assert large_sha[key] == row["source_sha256"]
        if key in extra:
            details.append([key, split.get(key, "review"), row["samples"] / 24000, ", ".join(row["flags"])])
        if key in val:
            assert by_id[key]["text"] == row["text"] and by_id[key]["phonemes"] == row["phonemes"]
            assert sha(ROOT / by_id[key]["audio"]) == row["audio_sha256"]
        if (i + 1) % 500 == 0:
            print(i + 1, flush=True)
    training = [r for r in rows if r["split"] in ("train", "candidate")]
    texts = {normalized(r["text"]) for r in training}
    hashes = {r["source_sha256"] for r in training}
    assert len(texts) == len(hashes) == len(training)
    assert not texts & (val_text | held_text)
    assert not hashes & (held_hash | {prior[k]["source_sha256"] for k in val})
    more = [r for r in training if r["split"] == "candidate"]
    assert not {r["source_sha256"] for r in more} & set(large_sha.values())
    assert not {normalized(r["text"]) for r in more} & {normalized(r["transcript"]) for r in large.values()}
    assert all(r["source_samples"] <= 720000 and r["samples"] <= 360000 for r in training)
    reserve_dir = OUT / "reserved-test"
    reserve_dir.mkdir(exist_ok=True)
    fixed(reserve_dir / "ids.json", sorted(reserve))
    fixed(
        reserve_dir / "source.json",
        dict(
            folder=str(test),
            files={
                k: dict(speaker_id=0, source_sha256=sha(test / "wavs" / f"{k}.wav")) for k in sorted(reserve)
            },
            metadata_sha256=sha(test / "metadata.csv"),
        ),
    )
    stats = dict(
        five_hour_main=len(main),
        ten_hour_main=len(large),
        shared=len(set(main) & set(large)),
        only_five=len(extra),
        only_five_split=dict(collections.Counter(r[1] for r in details)),
        verified_validation=len(val),
        reserved_test=len(reserve),
        unused_eval=len(held) - len(reserve),
        text_overlap=0,
        audio_overlap=0,
        combined_candidates=len(training),
        combined_seconds=sum(r["samples"] for r in training) / 24000,
        extra_seconds=sum(r["samples"] for r in more) / 24000,
        above_limit=0,
        additional_beyond_prior_candidates=0,
        test_evaluated=False,
        training_started=False,
    )
    with (OUT / "five-hour-only.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["clip_id", "split", "trimmed_seconds", "review_flag"])
        w.writerows(details)
    write(OUT / "five-hour-audit.json", stats)
    print(stats, flush=True)


if __name__ == "__main__":
    audit()
