"""Materialize a gated single-speaker E4 snapshot with frozen IDs and frame overlaps."""

import numpy as np
import torch

from .e4_batch1 import B as RUN
from .e4_plan import SETTINGS
from .e4_prepare import OUT, read, sha
from .e4_gaps import guidance


def load():
    gate = read(RUN / "gate.json")
    if not gate["automatic_checks_pass"] or not all(gate["checks"].values()):
        raise ValueError("E4 data checks failed. See gate.json before training.")
    source = read(RUN / "source.json")
    ann = read(RUN / "sentence-ctc.json")
    cert = read(RUN / "codes-verified.json")
    ids = read(RUN / "filtered-split.json")
    assert ids["source"] == cert["source"] == ann["source"] == sha(RUN / "source.json")
    assert cert["four"] == sha(RUN / "targets4.npz") and cert["eight"] == sha(RUN / "staged8.npz")
    assert read(RUN / "e4-settings.plan.json") == SETTINGS
    assert source["inventory"] == read(OUT / "inventory.json")
    assert source["speaker_map"] == read(OUT / "speakers.json") == {"syspin_hi_f_spk001": 0}
    selected = set(ids["train"] + ids["validation"])
    assert (
        gate["source"] == ids["source"]
        and len(ids["train"]) == 4535
        and len(selected) == cert["clips"] == 4655
    )
    assert len(selected) == gate["training_count"] + 120 and selected.isdisjoint(ids["test"])
    assert set(ids["validation"]) == {r["clip_id"] for r in read(OUT / "validation/e3-validation.json")}
    assert set(ids["test"]) == set(read(OUT / "validation/test-reserved.json"))
    split = {s: ids[s] for s in ("train", "validation")}
    lookup = {r["clip_id"]: r for r in source["rows"] if r["clip_id"] in selected}
    items, counts, guides = {}, {}, {}
    vocab = source["vocab"]
    with np.load(RUN / "targets4.npz", allow_pickle=False) as store:
        for s, keys in split.items():
            for k in keys:
                row = lookup[k]
                assert row["split"] == s and row["speaker_id"] == 0 and not row["flags"]
                counts[k] = row["samples"]
                x = torch.tensor(row["phone_ids"])
                y = torch.tensor(store[k], dtype=torch.long)
                assert 0 < counts[k] <= 360000 and y.shape == ((counts[k] + 1919) // 1920, 4)
                items[k] = (x, y)
            keys.sort(key=counts.get)
    qc = read(RUN / "timing-summary.json")
    assert qc["source"] == ids["source"] and qc["policy"] == gate["alignment_policy"]
    gap_file = RUN / "gap-review/gaps.json"
    manifest = read(gap_file)
    if (
        qc["policy"] != "pause_gaps"
        or qc["gap_sha"] != sha(gap_file)
        or manifest["source"] != ids["source"]
        or manifest["alignment"] != sha(RUN / "sentence-ctc.json")
        or set(manifest["gaps"]) != {r["clip_id"] for r in ann["rows"]}
    ):
        raise ValueError("The pause targets do not match these E4 alignments.")
    eligible = {m["clip_id"] for m in qc["metrics"] if not m["flags"]}
    assert set(split["train"]) <= eligible
    for r in ann["rows"]:
        k = r["clip_id"]
        if k not in selected:
            continue
        assert r["split"] == lookup[k]["split"] == "train"
        words = r["phones"]
        sizes = np.diff([0, *r["ctc_ends_samples"]])
        assert sizes.min() > 0 and sizes.sum() == counts[k]
        assert [p for word in words for p in [*word, " "]] == lookup[k]["phonemes"]
        guides[k] = guidance(words, r["ctc_ends_samples"], manifest["gaps"][k])
        assert torch.equal(guides[k].sum(0) > 0, items[k][0] != 1)
        assert guides[k].shape == (len(items[k][1]), len(items[k][0]))
    assert set(guides) == set(split["train"])
    return items, split, vocab, counts, guides
