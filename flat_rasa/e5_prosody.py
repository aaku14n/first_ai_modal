"""Balanced, matched-seed prosody test. Text is complete at inference for pitch conditioning."""

import os
import random

import torch

from .e5_before_main import DEST, PAIRS, SEEDS, codec, inputs, model, table, wav
from .e5_eval_metrics import pauses, pitch_slope, summary
from .e5_gaps import guidance
from .e5_punct import encode, tokenize
from .train_e5 import write


def panel(rows, v):
    candidates = [k for k, r in rows.items() if 81 in r["runtime_ids"]]
    random.Random(314159).shuffle(candidates)
    left = 50
    chosen = []
    for k in candidates:
        row = rows[k]
        count = row["runtime_ids"].count(81)
        if count > left:
            continue
        entry = dict(row, **tokenize(row["text"], v))
        assert entry["phone_ids"] == row["runtime_ids"]
        guidance(entry)
        chosen.append(entry)
        left -= count
        if not left:
            break
    assert left == 0 and len(set(PAIRS)) == 30
    return chosen


@torch.inference_mode()
def run(m=None, v=None, c=None, folder=None):
    os.umask(0o077)
    torch.set_num_threads(1)
    folder = folder or DEST / "prosody"
    folder.mkdir(exist_ok=True)
    if m is None:
        m, v = model()
    m.first_temperature = 0.6
    from .e5_model import HalfPositionStop

    m.stop_policy = HalfPositionStop
    if c is None:
        c = codec(4)
    device = next(m.parameters()).device
    chosen = panel(inputs()[0], v)
    results = []
    questions = []

    def infer(tokens, q, seed, f):
        y, _, cap = m.generate(torch.tensor([tokens], device=device), seed=seed, sentence_type=q)
        pcm = c.model.decode(y.transpose(1, 2).contiguous())[0, 0].cpu().numpy()
        wav(folder / f, pcm * min(1.0, 0.999 / max(1e-8, float(abs(pcm).max()))))
        return pcm, bool(cap.item())

    for seed in SEEDS:
        for i, r in enumerate(chosen):
            a, cap = infer(r["runtime_ids"], r["sentence_type"], seed + i, f"{seed}-{r['clip_id']}.wav")
            results.append(dict(seed=seed, cap=cap, **pauses(r, a, m.center[0].cpu().numpy(), True)))
            table(folder / "commas.csv", results)
        print("Commas done", seed, len(chosen), flush=True)
        for j, text in enumerate(PAIRS):
            pair = dict(seed=seed, pair=j + 1, text=text)
            for q, suffix, label in [(1, "?", "question"), (0, "।", "statement")]:
                a, cap = infer(encode(text + suffix, v), q, seed + 100 + j, f"{seed}-{j:02}-{label}.wav")
                pair[label] = pitch_slope(a)
                pair[label + "_cap"] = cap
            valid = all(pair[k] is not None and not pair[k + "_cap"] for k in ("question", "statement"))
            pair["valid"] = valid
            pair["rise"] = bool(valid and pair["question"] > max(pair["statement"], 0))
            questions.append(pair)
            table(folder / "questions.csv", questions)
        out = {}
        for n in SEEDS:
            r = [x for x in results if x["seed"] == n]
            q = [x for x in questions if x["seed"] == n]
            if q:
                out[n] = dict(
                    **summary(r),
                    capped=sum(x["cap"] for x in r),
                    questions=len(q),
                    valid=sum(x["valid"] for x in q),
                    rising=sum(x["rise"] for x in q),
                )
        write(folder / "summary.json", out)
        print(out[seed], flush=True)


if __name__ == "__main__":
    run()
