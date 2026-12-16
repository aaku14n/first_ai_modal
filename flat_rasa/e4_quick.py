"""Round 39 inference-only checks, leaving the original E4 panel intact."""

import sys
import time

import numpy as np
import soundfile as sf
import torch

from .e4_benchmark import score
from .e4_stream_eval import DATA, ROOT, SEED, MimiCodec, StreamingModel, measure, read, sha, write

TRAIN = ROOT / "artifacts/clean-tts/wiki-depth/e4"
OUT = TRAIN / "round39-checks"
MODES = ["original", "gate06", "gate03", "gate05", "gate08"]


def inputs():
    base = read(TRAIN / "speech/best/manifest.json")
    assert base["round"] == 39 and len(base["keys"]) == 15
    assert base["checkpoint"] == sha(TRAIN / "best.pt")
    return base


def render():
    torch.set_num_threads(3)
    base = inputs()
    keys = base["keys"]
    OUT.mkdir(exist_ok=True)
    data = read(DATA / "source.json")
    rows = {r["clip_id"]: r for r in data["rows"] if r["split"] == "validation"}
    ck = torch.load(TRAIN / "best.pt", map_location="cpu", weights_only=True)
    assert ck["epoch"] == 39 and ck["vocab"] == data["vocab"] and set(keys) <= rows.keys()
    m = StreamingModel(len(ck["vocab"])).eval()
    m.load_state_dict(ck["model"], strict=True)
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", codebooks=4)
    write(
        OUT / "manifest.json",
        dict(
            round=39,
            keys=keys,
            modes=MODES,
            checkpoint=base["checkpoint"],
            top_k=20,
            seed=SEED,
            word_gap_ms=60,
        ),
    )
    for mode in MODES:
        m.focus_stop = mode != "original"
        m.first_temperature = 0.6 if mode == "original" else int(mode[-1]) / 10
        stats = []
        for i, k in enumerate(keys):
            name = f"{mode}-{i:02}"
            path = OUT / (name + ".wav")
            meta = OUT / (name + ".stop.json")
            if meta.exists() and path.exists() and read(meta)["sha256"] == sha(path):
                stats.append(read(meta))
                continue
            r = rows[k]
            codes, pcm, record = measure(m, codec, r["phone_ids"], 0.06, SEED + i, r["speaker_id"])
            sf.write(path, pcm, 24000, subtype="PCM_16")
            np.save(OUT / (name + ".npy"), codes.numpy())
            p = m.stream_stop
            arr = p.arrival.item()
            eos = p.first_eos.item()
            stats.append(
                dict(
                    mode=mode,
                    clip_id=k,
                    temperature=m.first_temperature,
                    arrival=arr,
                    first_eos=eos,
                    forced=bool(m.focus_stop and p.forced.item()),
                    early=bool(arr < 0 and not record["frame_cap"]),
                    overrun=arr >= 0 and len(codes) - 1 - arr > 5,
                    duration_error=abs(len(codes) * 0.08 - r["samples"] / 24000),
                    repeats=float((codes[1:, 0] == codes[:-1, 0]).float().mean()),
                    sha256=sha(path),
                    **record,
                )
            )
            write(meta, stats[-1])
            print(name, arr, eos, len(codes), flush=True)
        write(OUT / (mode + ".done.json"), stats)


def recognize():
    from .score_speech import load_asr

    asr = load_asr()
    for mode in MODES:
        while not (OUT / (mode + ".done.json")).is_file():
            time.sleep(2)
        for j in range(15):
            path = OUT / f"{mode}-{j:02}.wav"
            result = path.with_suffix(".json")
            if result.exists():
                continue
            from .e4_plan import SETTINGS
            from .e4_whisper import speech_samples

            opts = SETTINGS["evaluation"]["whisper"]
            segs, _ = asr.transcribe(
                speech_samples(path),
                task="transcribe",
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                vad_filter=False,
                **opts,
            )
            write(
                result,
                dict(sha256=sha(path), settings=opts, text=" ".join(s.text.strip() for s in segs).strip()),
            )
            print(mode, j, flush=True)
    score(OUT, asr)


if __name__ == "__main__":
    {"render": render, "score": recognize}[sys.argv[1]]()
