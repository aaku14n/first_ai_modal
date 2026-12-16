"""Separate runtime spelling mismatches from acoustic recognition errors on E4."""

import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from streaming_tts.hindi_phones import phones
from streaming_tts.syspin_frontend import encode, normalized_text, runtime
from streaming_tts.text_frontend import flat_phones

from .e4_quality import table
from .e4_quick import DATA, MODES, OUT, TRAIN, inputs, read, sha, write


def align(a, b):
    """Minimum edit alignment, diagonals preferred on ties."""
    d = [list(range(len(b) + 1))]
    for i, x in enumerate(a, 1):
        prev = d[-1]
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j - 1] + (x != y), prev[j] + 1, row[-1] + 1))
        d.append(row)
    i, j = len(a), len(b)
    path = []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            path.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            path.append((a[i - 1], None))
            i -= 1
        else:
            path.append((None, b[j - 1]))
            j -= 1
    return list(reversed(path))


def g2p():
    data = read(DATA / "source.json")
    rows = []
    tally = Counter()
    for r in data["rows"]:
        if r["split"] != "validation":
            continue
        text = r["text"]
        expected = [p for p in r["phonemes"] if p != " "]
        try:
            direct = flat_phones(text, phones)
            status = "unsupported token" if set(direct) - set(data["vocab"]) else "ok"
        except ValueError:
            status = "punctuation rejected"
        raw = [p for p in flat_phones(normalized_text(text), phones) if p != " "]
        fixed = runtime(text)
        delta = [(x, y) for x, y in align(expected, raw) if x != y]
        tally.update(delta)
        errors = sum(a != b for a, b in align(expected, [p for p in fixed if p != " "]))
        rows.append(
            dict(
                clip_id=r["clip_id"],
                text=text,
                unmodified_runtime=status,
                phones=len(expected),
                edits=len(delta),
                mapped_edits=errors,
                exact_ids=encode(text, data["vocab"]) == r["phone_ids"],
                labels=" ".join(expected),
                runtime_after_punctuation=" ".join(raw),
            )
        )
    assert len(rows) == 120
    table(OUT / "g2p.csv", rows)
    stats = dict(
        sentences=len(rows),
        direct=dict(Counter(r["unmodified_runtime"] for r in rows)),
        phones=sum(r["phones"] for r in rows),
        edits=sum(r["edits"] for r in rows),
        mapped_edits=sum(r["mapped_edits"] for r in rows),
        exact_ids=sum(r["exact_ids"] for r in rows),
        changes={f"{b} → {a}": n for (a, b), n in tally.items()},
    )
    print(stats)
    write(OUT / "g2p.json", stats)


def collapse(indices, inventory):
    result = []
    last = 0
    for t in indices:
        if t and t != last:
            result.append(inventory[t - 1])
        last = t
    return result


@torch.inference_mode()
def recognize():
    from .e4_ctc import features

    torch.set_num_threads(2)
    src = DATA.parent
    state = torch.load(src / "aligner.pt", map_location="cpu", weights_only=True)
    assert state["source"] == sha(src / "source.json")
    inventory = state["inventory"]
    net = nn.Sequential(
        nn.Conv1d(64, 96, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(96, 128, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(128, 128, 5, padding=2),
        nn.GELU(),
        nn.Conv1d(128, len(inventory) + 1, 1),
    )
    net.load_state_dict(state["weights"], strict=True)
    net.eval()
    keys = inputs()["keys"]
    data = {r["clip_id"]: r for r in read(DATA / "source.json")["rows"] if r["split"] == "validation"}
    assert len(data) == 120 and set(keys) <= data.keys()
    counters = {}
    clips = []
    totals = []
    events = []
    for mode in ["raw", "reference"] + MODES:
        if mode in MODES and not (OUT / f"{mode}.done.json").exists():
            continue
        batch = []
        for i, k in enumerate(keys):
            r = data[k]
            path = (
                Path(r["audio"])
                if mode == "raw"
                else (
                    TRAIN / "speech/best" / f"REF-{i:02}.wav"
                    if mode == "reference"
                    else OUT / f"{mode}-{i:02}.wav"
                )
            )
            if mode == "raw":
                assert sha(path) == r["audio_sha256"]
            batch.append(
                dict(
                    clip_id=k,
                    audio=str(path),
                    audio_sha256=sha(path),
                    phones=[[p for p in r["phonemes"] if p != " "]],
                )
            )
        counts = defaultdict(Counter)
        counters[mode] = counts
        n = edits = ins = deletes = 0
        for row, x, _y in features(batch, inventory)[0]:
            logits = net(F.pad(x.T[None], (0, 8)))[0, :, : len(x)]
            predicted = collapse(logits.argmax(0).tolist(), inventory)
            expected = row["phones"][0]
            pairs = align(expected, predicted)
            wrong = sum(a != b for a, b in pairs)
            n += len(expected)
            edits += wrong
            for j, (a, b) in enumerate(pairs):
                ins += a is None
                deletes += b is None
                if a:
                    counts[a][b] += 1
                if a != b:
                    events.append(
                        dict(mode=mode, clip_id=row["clip_id"], alignment_index=j, expected=a, heard=b)
                    )
            clips.append(
                dict(
                    mode=mode,
                    clip_id=row["clip_id"],
                    phones=len(expected),
                    edits=wrong,
                    per_pct=100 * wrong / len(expected),
                    expected=" ".join(expected),
                    recognized=" ".join(predicted),
                )
            )
        totals.append(
            dict(mode=mode, phones=n, edits=edits, insertions=ins, deletions=deletes, per_pct=100 * edits / n)
        )
        print(totals[-1], flush=True)
    ranked = []
    for mode, counts in counters.items():
        for p, c in counts.items():
            total = sum(c.values())
            hit = c[p]
            miss = Counter({k: v for k, v in c.items() if k != p})
            common = miss.most_common(1)
            base = counters["reference"][p][p]
            ranked.append(
                dict(
                    mode=mode,
                    phone=p,
                    examples=total,
                    matched=hit,
                    recall_pct=100 * hit / total,
                    reference_pct=100 * base / total,
                    drop_pp=100 * (base - hit) / total,
                    deleted=c[None],
                    top_confusion=(common[0][0] or "deleted") if common else "",
                    confusion_count=common[0][1] if common else 0,
                    low_support=total < 10,
                )
            )
    # Keep paired contrasts separate from other confusions and deletions.
    groups = {
        "क / ख": ["k", "kʰ"],
        "ट / त": ["ʈ", "t"],
        "ठ / थ": ["ʈʰ", "tʰ"],
        "ड / द": ["ɖ", "d"],
        "न / ण": ["n", "ɳ"],
        "प / फ": ["p", "pʰ"],
        "ब / भ": ["b", "bʰ"],
        "aspirated stops": ["kʰ", "ɡʰ", "cʰ", "ɟʰ", "ʈʰ", "ɖʰ", "tʰ", "dʰ", "pʰ", "bʰ"],
        "nasal vowels": [p for p in inventory if "̃" in p],
        "schwa": ["ə"],
    }
    groups_out = []
    for mode, counts in counters.items():
        for name, symbols in groups.items():
            n = sum(sum(counts[p].values()) for p in symbols)
            hit = sum(counts[p][p] for p in symbols)
            ref = sum(counters["reference"][p][p] for p in symbols)
            pair = (
                sum(counts[p][q] for p in symbols for q in symbols if p != q) if len(symbols) == 2 else None
            )
            groups_out.append(
                dict(
                    mode=mode,
                    group=name,
                    phones=" ".join(symbols),
                    examples=n,
                    matched=hit,
                    recall_pct=100 * hit / n if n else None,
                    reference_pct=100 * ref / n if n else None,
                    drop_pp=100 * (ref - hit) / n if n else None,
                    within_pair_substitutions=pair,
                    deletions=sum(counts[p][None] for p in symbols),
                    low_support=n < 10,
                )
            )
    table(OUT / "phone-groups.csv", groups_out)
    ranked.sort(key=lambda r: (r["mode"], r["low_support"], -r["drop_pp"], r["recall_pct"]))
    for name, rows in [
        ("phones", ranked),
        ("phone-clips", clips),
        ("phone-errors", events),
        ("phone-summary", totals),
    ]:
        table(OUT / (name + ".csv"), rows)


if __name__ == "__main__":
    {"g2p": g2p, "ctc": recognize}[sys.argv[1]]()
