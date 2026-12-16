"""Consolidate verified additions for the pre-expansion E4 snapshot. Does not launch TTS."""

import argparse

import torch

from streaming_tts.monitoring import normalized

from .e4_prepare import OUT, fixed, read, sha, write
from .syspin_features import groups

HERE = OUT / "before-expansion"


def combine():
    from .e4_prepare import DOWNLOAD
    from .e4_reconcile import metadata

    d = read(OUT / "staged.json")
    audit = read(OUT / "five-hour-audit.json")
    assert audit["audio_overlap"] == audit["text_overlap"] == 0
    held = metadata(DOWNLOAD.with_name("syspin_hi_f_5h") / "test_eval")
    reserved = read(OUT / "validation/test-reserved.json")
    assert len(reserved) == 20 and set(reserved) <= set(held)
    for row in d["rows"]:
        if row["split"] == "candidate":
            assert row["e3_only"]
            row["split"] = "train"
    train = [r for r in d["rows"] if r["split"] == "train"]
    val = [r for r in d["rows"] if r["split"] == "validation"]
    assert len(train) == 4271 and len(val) == 120
    assert {r["clip_id"] for r in val} == {r["clip_id"] for r in read(OUT / "validation/e3-validation.json")}
    ids = {r["clip_id"] for r in train + val}
    assert ids.isdisjoint(held) and len(ids) == len(train + val)
    assert len({r["audio_sha256"] for r in train + val}) == len(ids)
    text = {normalized(r["text"]) for r in train}
    assert len(text) == len(train) and text.isdisjoint(normalized(r["text"]) for r in val)
    assert text.isdisjoint(normalized(v) for v in held.values())
    assert all(
        r["style"] == "neutral"
        and r["speaker_id"] == 0
        and max(r["samples"] / 24000, r["source_samples"] / 48000) <= 15
        and not r["flags"]
        for r in train + val
    )
    assert all([d["vocab"][p] for p in r["phonemes"]] == r["phone_ids"] for r in train + val)
    HERE.mkdir(exist_ok=True)
    d.update(
        test_ids=reserved, source_sha256=sha(OUT / "staged.json"), speaker_map=read(OUT / "speakers.json")
    )
    fixed(HERE / "source.json", d)


def align(folder=HERE, expected=4271):
    from .e4_ctc import features, fit

    torch.set_num_threads(3)
    src = folder / "source.json"
    d = read(src)
    rows = [
        dict(
            clip_id=r["clip_id"],
            audio=r["audio"],
            audio_sha256=r["audio_sha256"],
            speaker_id=r["speaker_id"],
            split="train",
            phones=groups(r["phonemes"]),
        )
        for r in d["rows"]
        if r["split"] == "train"
    ]
    assert len(rows) == expected

    def capture(net):
        temp = folder / "aligner.tmp.pt"
        torch.save(dict(weights=net.state_dict(), source=sha(src), inventory=d["inventory"]), temp)
        temp.replace(folder / "aligner.pt")

    print("Preparing CTC features for", len(rows), flush=True)
    result = fit(*features(rows, d["inventory"]), capture=capture)
    result["source"] = sha(src)
    write(folder / "sentence-ctc.json", result)
    print("Saved", len(result["rows"]), "alignments", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["combine", "align"])
    args = parser.parse_args()
    (combine if args.task == "combine" else align)()
