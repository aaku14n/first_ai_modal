"""Use paired SYSPIN for training. Keep final test audio and all other datasets out of model inputs."""

import numpy as np
import torch

from . import phone_guide
from .model import CAP
from .syspin import OUT, read, sha
from .syspin_features import selected


def load():
    rows, inventory = selected()
    vocab = {" ": 1, **{p: i + 2 for i, p in enumerate(inventory)}}
    assert set(vocab) == {p for r in rows if r["split"] == "train" for p in r["phonemes"]}
    items, counts = {}, {}
    split = {"train": [], "validation": []}
    cert = read(OUT / "codec.json")
    assert cert["source"] == sha(OUT / "source.json") and cert["sha"] == sha(OUT / "targets.npz")
    assert cert["codec"]["codebooks"] == 4
    with np.load(OUT / "targets.npz", allow_pickle=False) as targets:
        assert set(targets.files) == {r["clip_id"] for r in rows}
        for r in rows:
            k = r["clip_id"]
            counts[k] = r["samples"]
            x = torch.tensor([vocab[t] for t in r["phonemes"]])
            a = targets[k]
            assert a.shape == ((counts[k] + 1919) // 1920, 4) and 0 < len(a) <= CAP
            assert 0 <= a.min() <= a.max() < 2048 and k not in items
            items[k] = (x, torch.from_numpy(a).long())
            split[r["split"]].append(k)
    for keys in split.values():
        keys.sort(key=counts.get)
    assert [len(split[k]) for k in ("train", "validation")] == [2013, 120]
    from streaming_tts.monitoring import normalized

    texts = read(OUT / "display.json")
    train_texts = {normalized(texts[k]) for k in split["train"]}
    val_texts = {normalized(texts[k]) for k in split["validation"]}
    assert len(train_texts) == 2013 and len(val_texts) == 120 and not train_texts & val_texts
    assert not set(items) & set(read(OUT / "test-reserved.json"))
    assert all(k.startswith("IISc_SYSPINProject_hi_f_") for k in split["train"])
    alignment = read(OUT / "sentence-ctc.json")
    assert alignment["source"] == cert["source"] and alignment["fit_split"] == "train"
    guides = {}
    for r in alignment["rows"]:
        k = r["clip_id"]
        x, y = items[k]
        word_groups = r["phones"]
        assert x.tolist() == [vocab[p] for word in word_groups for p in [*word, " "]]
        ds = np.diff([0, *r["ctc_ends_samples"]])
        assert ds.sum() == counts[k] and ds.min() > 0 and len(ds) == len(r["ctc_peaks"])
        cuts = np.cumsum(list(map(len, word_groups)))[:-1]
        timing = dict(samples=[a.tolist() for a in np.split(ds, cuts)], gaps=[0] * (len(cuts) + 2))
        g = phone_guide.targets(word_groups, timing, counts[k])
        assert g.shape == (len(y), len(x)) and not g[:, x.eq(1)].any()
        guides[k] = g
    assert set(guides) == set(split["train"])
    return items, split, vocab, counts, guides
