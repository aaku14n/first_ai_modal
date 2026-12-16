"""Translate frozen release rows into explicit per-example conditioning. No E5 mutation."""

import unicodedata

from .plan import CONFIG, RESERVED_SPEAKERS, read
from .rules import role
from .shared_pool import POOL, SLOT, shared_delivery

SENTENCE = {"statement": 0, "question": 1, "exclamation": 2, "unknown": 3}
STYLE = {"read": 0, "narration": 1, "conversational": 2, "news": 3, "acted": 4, "spontaneous": 5}


def mapping(speakers):
    cfg = read(CONFIG)["speakers"]
    m = {"spk_0001": 0, POOL: SLOT}
    next_slot = 1
    for r in sorted(speakers, key=lambda x: x["speaker_id"]):
        s = r["speaker_id"]
        if s in RESERVED_SPEAKERS:
            raise ValueError("Reserved speaker ID")
        if r["role"] == "clone_holdout" or s == "spk_0001":
            continue
        if s in m:
            raise ValueError("Duplicate speaker")
        if not s.startswith("spk_") or not r["identity_frozen"]:
            raise ValueError("Provisional identity")
        if role(float(r["minutes_total"]), cfg) != r["role"]:
            raise ValueError("Stale role")
        if r["role"] == "minor":
            if cfg["pool"] not in m:
                m[cfg["pool"]] = 10
            m[s] = m[cfg["pool"]]
        else:
            if next_slot > 9:
                raise ValueError("More than nine distinct non-minor speaker slots")
            m[s] = next_slot
            next_slot += 1
    return m


def vector(row, ids):
    from .exclusions import excluded

    if excluded(row):
        raise ValueError("Recording excluded by speaker review")
    if row["split"] not in ("train", "validation"):
        raise ValueError("Outside optimization split")
    if row.get("speaker") == "syspin_hi_f_spk001":
        q = row["sentence_type"]
        if q not in (0, 1, 2, 3):
            raise ValueError("Invalid legacy sentence")
        return 0, 0, q
    if row["speaker_id"]==POOL and not shared_delivery(row):
        raise ValueError("Unverified shared voice")
    slot = ids[row["speaker_id"]]
    if slot == 0:
        raise ValueError("SYSPIN speaker slot reserved")
    kind = (
        "unknown"
        if row.get("kind") in {"audiobooks", "podcasts"}
        or row.get("origin") in {"scraped-hi", "audiobooks", "podcasts"}
        else row["sentence_type"]
    )
    return slot, STYLE[row["style"]], SENTENCE[kind]


def prepare_row(row, vocab):
    if row.get("speaker") == "syspin_hi_f_spk001":
        return row
    from flat_rasa.e5_punct import tokenize

    canon = {unicodedata.normalize("NFC", x): x for x in vocab}
    if len(canon) != len(vocab):
        raise ValueError("Ambiguous NFC vocabulary")
    units = row.get("phoneme_words", row["phonemes"])
    if not units or any(not isinstance(g, list) or not g for g in units):
        raise ValueError("Expected word-level phonemes")
    groups = [
        [canon[unicodedata.normalize("NFC", x)] for x in g]
        for g in units
        if g not in [[","], ["।"], ["?"], ["!"]]
    ]
    t = tokenize(row["text_punct"], vocab, groups, terminal=False)
    if t["text_punct"] != row["text_punct"]:
        raise ValueError("Text drift")
    if "phoneme_words" in row:
        if row.get("phone_ids") != t["phone_ids"]:
            raise ValueError("Saved punctuation and phone IDs differ")
        expected = []
        marks = {m["word"]: m["token"] for m in t["marks"]}
        for i, group in enumerate(groups):
            expected.append([unicodedata.normalize("NFC", s) for s in group])
            if i in marks:
                expected.append([marks[i]])
        if expected != units:
            raise ValueError("Punctuation moved to a different word")
        if all(isinstance(p, str) for p in row["phonemes"]):
            flat = [p for group in groups for p in group + [" "]]
            if [unicodedata.normalize("NFC", p) for p in flat] != [
                unicodedata.normalize("NFC", p) for p in row["phonemes"]
            ]:
                raise ValueError("Pronunciation changed")
    n = round(row["duration_s"] * 24000)
    ends = [round(s * 24000) for s in row["alignment"]["phone_ends_s"]] if "alignment" in row else row["ctc_ends_samples"]
    if len(ends) != sum(map(len,groups)) or not ends or ends[-1]!=n or any(a>=b for a,b in zip([0]+ends,ends)):
        raise ValueError("Invalid phone boundaries")
    if "ctc_ends_samples" in row and row["ctc_ends_samples"]!=ends:
        raise ValueError("Conflicting timing data")
    return dict(
        row,
        phone_ids=t["phone_ids"],
        marks=t["marks"],
        samples=n,
        ctc_ends_samples=ends,
        gaps=row["gaps"]
        if "gaps" in row
        else [(round(p["start_s"] * 24000), round(p["end_s"] * 24000)) for p in row["pauses"]],
    )


def build_model(vocab, ids, width):
    import torch

    from flat_rasa.e5_model import StreamingModel

    if not torch.cuda.is_available():
        raise RuntimeError("Cloud CUDA only")
    model = StreamingModel(max(vocab.values()), books=8, width=width, depth=4)
    if width != 320 or max(ids.values()) >= model.speakers.num_embeddings:
        raise ValueError("Parent dimensions incompatible")
    return model.cuda()


def batch(examples, ids, vocab, training):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from flat_rasa.e5_gaps import guidance
    from flat_rasa.e5_plan import MODEL
    from flat_rasa.phone_guide import pack

    if not torch.cuda.is_available():
        raise RuntimeError("Cloud CUDA only")
    x = []
    y = []
    g = {}
    names = []
    labels = []
    for raw, codes in examples:
        if raw["split"] != ("train" if training else "validation"):
            raise ValueError("Split leakage")
        labels.append(vector(raw, ids))
        r = prepare_row(raw, vocab)
        k = r["clip_id"]
        if k in g:
            raise ValueError("Duplicate example")
        names.append(k)
        guide = guidance(r)
        phone = torch.tensor(r["phone_ids"], dtype=torch.long)
        if training:
            keep = phone.ne(vocab[","]) | (torch.rand(len(phone)) >= MODEL["comma_dropout"])
            guide = guide[:, keep]
            phone = phone[keep]
        if codes.shape != (len(guide), 8):
            raise ValueError("Wrong frame or book count")
        x.append(phone)
        y.append(torch.as_tensor(codes, dtype=torch.long, device="cuda"))
        g[k] = guide
    speaker, style, sentence = torch.tensor(labels, device="cuda").T
    return (
        pad_sequence(x, batch_first=True).cuda(),
        pad_sequence(y, batch_first=True, padding_value=-100),
        pack(g, names, "cuda"),
        dict(speaker_id=speaker, style_id=style, sentence_type=sentence),
    )
