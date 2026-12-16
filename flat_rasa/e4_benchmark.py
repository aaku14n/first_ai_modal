"""E3 checkpoint comparison and common Hindi scoring for exported E4 panels."""

import argparse
import csv
import statistics
from collections import Counter

from .e3_speech import RUN as E3
from .e4_plan import SETTINGS
from .e4_whisper import OUT, ROOT, RUN, read, sha, write

BASE = RUN / "e3-comparison"
MODES = ["REF", "TF", "O-greedy", "free"]


def render():
    from unittest.mock import patch

    import numpy as np
    import torch

    from streaming_tts.codec import MimiCodec

    from . import train_e3 as e
    from .e3_audio import decode
    from .model import SEED, batch

    torch.set_num_threads(2)
    BASE.mkdir(exist_ok=True)
    ck = E3 / "best.pt"
    state = torch.load(ck, map_location="cpu", weights_only=True)
    assert state["epoch"] == 33 and state["arm"] == "e3"
    names = read(OUT / "validation/panel-ids.json")[:15]
    assert names == state["info"]["speech_keys"][:15]
    items, split, vocab, *_ = e.e3_data.load()
    assert set(names) <= set(split["validation"]) and vocab == state["vocab"]
    m = e.tuned.build(4, len(vocab))
    m.load_state_dict(state["model"], strict=True)
    m.eval()
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=4)
    with torch.inference_mode():
        for j in range(0, 15, 5):
            keys = names[j : j + 5]
            x, y = batch(items, keys, "cpu")
            logits, _ = m(x, y)
            tf = torch.cat([y[:, :, :1], logits[:, :, 1:].argmax(-1)], 2)
            with patch("flat_rasa.e2_model.sample", lambda z, **kw: z.argmax(-1)):
                oracle = m.generate(x, real_first=y[:, :, 0], seed=SEED + j + 1)[0]
            free = m.generate(x, seed=SEED + j + 1)[0]
            for mode, seq in zip(MODES, [y, tf, oracle, free], strict=True):
                for i, a in enumerate(seq):
                    arr = a[a[:, 0] >= 0].numpy().astype(np.int16)
                    decode(codec, arr, BASE / f"{mode}-{i + j:02}.wav")
            print("Prepared", j + 5, flush=True)
    write(
        BASE / "manifest.json",
        dict(checkpoint=sha(ck), round=33, keys=names, modes=MODES, free="E3 native sampling 0.8 / 50"),
    )


def score(folder, asr=None):
    from streaming_tts.monitoring import normalized

    from .e2_score import errors, load_asr
    from .e4_whisper import speech_samples

    use_samples = asr is not None
    if asr is None:
        asr = load_asr()
    manifest = read(folder / "manifest.json")
    keys = manifest["keys"]
    assert keys == read(OUT / "validation/panel-ids.json")[:15]
    labels = {r["clip_id"]: r["text"] for r in read(OUT / "validation/e3-validation.json")}
    opts = SETTINGS["evaluation"]["whisper"]
    results = []
    summary = []
    transcribed = {}
    for mode in manifest["modes"]:
        rows = []
        for i, k in enumerate(keys):
            f = folder / f"{mode}-{i:02}.wav"
            cache = f.with_suffix(".json")
            sig = sha(f)
            if not cache.exists() and sig in transcribed:
                write(cache,transcribed[sig])
            if not cache.exists():
                segs, _ = asr.transcribe(
                    speech_samples(f) if use_samples else str(f),
                    task="transcribe",
                    beam_size=1,
                    temperature=0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    **opts,
                )
                write(
                    cache,
                    dict(sha256=sig, settings=opts, text=" ".join(s.text.strip() for s in segs).strip()),
                )
            text = read(cache)
            assert text["sha256"] == sig and text["settings"] == opts
            transcribed[sig] = text
            b = text["text"]
            stats = errors(labels[k], b)
            words = normalized(b).split()
            triples = Counter(zip(words, words[1:], words[2:], strict=False))
            rows.append(
                dict(
                    mode=mode,
                    clip_id=k,
                    speaker_id=0,
                    expected=labels[k],
                    recognized=b,
                    cer=min(100, 100 * stats["character_edits"] / stats["characters"]),
                    wer=100 * stats["word_edits"] / stats["words"],
                    loop=max(triples.values(), default=0) >= 3,
                    **stats,
                )
            )
        results += rows
        avg = dict(
            mode=mode,
            mean_capped_cer=statistics.mean(r["cer"] for r in rows),
            median_capped_cer=statistics.median(r["cer"] for r in rows),
            mean_wer=statistics.mean(r["wer"] for r in rows),
            loop_clips=sum(r["loop"] for r in rows),
            clips=len(rows),
        )
        summary.append(avg)
        print(avg, flush=True)
        for name, records in [("scores", summary), ("details", results)]:
            with (folder / f"{name}.tmp").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(records[0]))
                w.writeheader()
                w.writerows(records)
            (folder / f"{name}.tmp").replace(folder / f"{name}.csv")
    write(folder / "scores.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["render", "score"])
    args = parser.parse_args()
    if args.mode == "render":
        render()
    else:
        score(BASE)
