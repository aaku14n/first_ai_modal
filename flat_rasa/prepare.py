"""Validate originals against Mimi receipts and publish timing-free training examples."""

import csv
import hashlib
import json

import numpy as np
import soundfile as sf

from .settings import OUT, ROOT, WIKI_ONLY

BASE = ROOT / "artifacts/rasa-three"
EXTRA = "HIN_M_DISGUST_00106"  # previous exclusion was solely a phoneme duration floor

SKIP = ["HIN_M_CONV_01471", "HIN_M_CONV_03146", "HIN_M_DIGI_00032", "HIN_M_BOOK_01211"]
PREVIEW = ["HIN_M_WIKI_02264", "HIN_M_CONV_01809", "HIN_M_WIKI_01465", "HIN_M_BB_00001", "HIN_M_BOOK_00047"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quiet_ms(x):
    a = x[: len(x) // 240 * 240].reshape(-1, 240)
    active = np.flatnonzero((np.mean(a * a, 1) >= 1e-5) | (np.max(np.abs(a), 1) >= 0.02))
    if not len(active):
        raise ValueError("No audible frame")
    return 10 * int(active[0])


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    source = json.loads((BASE / "source.json").read_text())["rows"]
    pilot = json.loads((BASE / "bundle/pilot.json").read_text())
    known = {r["clip_id"]: r for r in pilot["rows"]}
    held = {
        r["clip_id"]
        for r in json.loads(
            (ROOT / "artifacts/live/neutral-phones/timed-hundred-eval/evaluation_manifest.json").read_text()
        )["heldout"]
    }
    audit, dataset, codes, labels = [], [], {}, {}
    for r in source:
        key = r["clip_id"]
        if WIKI_ONLY and r["style"] != "WIKI":
            continue
        if key in SKIP or (key not in known and key != EXTRA):
            continue
        f = ROOT / r["audio"]
        sha = digest(f)
        assert sha == r["audio_sha256"]
        x, sr = sf.read(f)
        assert x.ndim == 1 and sr == 24000 and np.isfinite(x).all() and len(x) == r["samples"]
        if len(x) > 15 * sr:
            continue
        q = [quiet_ms(x), quiet_ms(x[::-1])]
        assert max(q) <= 30, (key, q)
        ends = [float(np.max(np.abs(z[:240]))) for z in (x, x[::-1])]
        audit.append([key, r["lead_removed"] / 24, r["tail_removed"] / 24, *q, *ends])
        path = BASE / "codes" / (sha + ".npy")
        cert = json.loads(path.with_suffix(".json").read_text())
        assert cert["source"] == sha and cert["sha"] == digest(path) and cert["codec"] == pilot["codec"]
        a = np.load(path, allow_pickle=False)
        assert (
            a.shape == ((len(x) + 1919) // 1920, 8) and a.dtype == np.int16 and 0 <= a.min() <= a.max() < 2048
        )
        if key in known:
            prev = known[key]
            assert prev["target_sha256"] == hashlib.sha256(a.tobytes()).hexdigest()
            assert (prev["split"], prev["text"], prev["audio_sha256"]) == (r["split"], r["text"], sha)
        phones = []
        for word, group in zip(r["text"].split(), r["phones"], strict=True):
            assert group and all(isinstance(p, str) and p.strip() and p != "." for p in group)
            if key in known:
                assert group == pilot["lexicon"][word]
            phones.extend([*group, " "])
        role = "heldout" if key in held else r["split"]
        if key in held:
            assert r["split"] == "validation"
        dataset.append(dict(clip_id=key, split=role, phonemes=phones))
        labels[key] = r["text"]
        codes[key] = a
    assert (
        len(dataset)
        == len(codes)
        == len(set(labels.values()))
        == len({hashlib.sha256(a.tobytes()).hexdigest() for a in codes.values()})
        == (529 if WIKI_ONLY else 2888)
    )
    counts = {k: sum(r["split"] == k for r in dataset) for k in ["train", "validation", "heldout"]}
    assert list(counts.values()) == ([472, 56, 1] if WIKI_ONLY else [2592, 286, 10])
    with (OUT / "audio-check.csv").open("w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "clip",
                "removed_left_ms",
                "removed_right_ms",
                "quiet_left_ms",
                "quiet_right_ms",
                "first_10ms_peak",
                "last_10ms_peak",
            ]
        )
        w.writerows(audit)
    np.savez_compressed(OUT / "targets.npz", **codes)
    (OUT / "phones.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dataset))
    (OUT / "display.json").write_text(json.dumps(labels, ensure_ascii=False))
    print(
        counts,
        "max edge quiet",
        max(max(r[3:5]) for r in audit),
        "trimmed",
        sum(bool(r[1] or r[2]) for r in audit),
        "frames",
        sum(map(len, codes.values())),
    )


if __name__ == "__main__":
    prepare()
