"""Measure both Mimi references with identical prompts, model and scoring settings."""

import os

import numpy as np
import soundfile as sf
import torch

from streaming_tts.codec import MimiCodec

from .e4_benchmark import score
from .e5_data import ROOT, digest, read
from .train_e5 import write


def decode(codec, a, path):
    if a.ndim != 2 or a.shape[1] not in (4, 8) or len(a) == 0 or a.min() < 0 or a.max() >= 2048:
        raise ValueError("Invalid codes for decode")
    codes = torch.tensor(a.T.copy(), dtype=torch.long)[None]
    pcm = codec.model.decode(codes.to(codec.device))[0, 0].cpu().numpy()
    if len(pcm) != 1920 * len(a) or not np.isfinite(pcm).all():
        raise ValueError("Invalid Mimi output")
    tmp = path.with_suffix(".pending.wav")
    sf.write(tmp, pcm * min(1.0, 0.999 / max(float(np.max(abs(pcm))), 1e-8)), 24000, subtype="PCM_16")
    tmp.replace(path)


def reference_cache(folder):
    """Reuse only identical four-codebook WAVs from the same Hindi panel and settings."""
    from .e4_plan import SETTINGS

    ref = ROOT.parent / "transcript-only/paired-reference"
    if (
        not (ref / "manifest.json").is_file()
        or read(ref / "manifest.json")["keys"] != read(folder / "manifest.json")["keys"]
    ):
        return 0
    count = 0
    for i in range(15):
        f = folder / f"REF-{i:02d}.wav"
        src = ref / f"REF4-{i:02d}.json"
        if not f.exists() or not src.exists() or f.with_suffix(".json").exists():
            continue
        hit = read(src)
        if hit["sha256"] == digest(f) and hit["settings"] == SETTINGS["evaluation"]["whisper"]:
            write(f.with_suffix(".json"), hit)
            count += 1
    return count


def score_panel(folder):
    """Use a separate local Whisper environment when PyTorch lacks the recognizer."""
    import importlib.util
    import subprocess
    from pathlib import Path

    reference_cache(folder)
    if importlib.util.find_spec("faster_whisper") is not None:
        return score(folder)
    exe = Path(os.environ.get("E5_ASR_PYTHON", "../voice-studio-self-host/.venv/bin/python"))
    if not exe.is_file():
        raise FileNotFoundError("Set E5_ASR_PYTHON to the Whisper environment")
    cmd = (
        "from pathlib import Path;import sys;"
        "from flat_rasa.e4_benchmark import score;score(Path(sys.argv[1]))"
    )
    subprocess.run([str(exe), "-c", cmd, str(folder.resolve())], check=True)


@torch.inference_mode()
def run():
    os.umask(0o077)
    torch.set_num_threads(3)
    out = ROOT / "paired-reference"
    out.mkdir(exist_ok=True)
    ids = read(ROOT / "panel-ids.json")
    files = read(ROOT / "audit.json")["files"]
    if any(digest(ROOT / n) != files[n] for n in ("targets4.npz", "staged8.npz", "panel-ids.json")):
        raise ValueError("Input changed")
    with np.load(ROOT / "targets4.npz") as a, np.load(ROOT / "staged8.npz") as b:
        for k in ids:
            if not np.array_equal(a[k], b[k][:, :4]):
                raise ValueError(k)
        for n, z in [(4, a), (8, b)]:
            codec = MimiCodec(ROOT.parents[1] / "mimi/receipt.json", codebooks=n)
            for i, k in enumerate(ids):
                decode(codec, z[k], out / f"REF{n}-{i:02}.wav")
            print("Decoded", n, len(ids), flush=True)
            del codec
    write(out / "manifest.json", dict(modes=["REF4", "REF8"], keys=ids))
    score_panel(out)


if __name__ == "__main__":
    run()
