"""Use the frozen Hindi split, annotations and cached Mimi codes. No model checkpoint is read."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "artifacts/live/neutral-phones/timed-hundred-eval"
RASA = ROOT / "artifacts/rasa-three"
FRAME = 1920  # 80 ms at 24 kHz
PAD, GAP = 0, 1


@dataclass
class Clip:
    name: str
    text: str
    tokens: torch.Tensor
    samples: torch.Tensor
    confidence: torch.Tensor
    codes: torch.Tensor


def tokenize(groups, vocab):
    # Each boundary has its own duration, including zero between connected words.
    ids = [GAP]
    for group in groups:
        ids.extend(vocab[p] for p in group)
        ids.append(GAP)
    return torch.tensor(ids, dtype=torch.long)


def read_data():
    train = json.loads((SPLIT / "manifest.json").read_text())
    splits = {"train": train, **json.loads((SPLIT / "evaluation_manifest.json").read_text())}
    lexicon = {}
    for r in train:
        for word, phones in zip(r["text"].split(), r["groups"], strict=True):
            if lexicon.setdefault(word, phones) != phones:
                raise ValueError(f"Inconsistent lexicon entry for {word}")
    vocab = {p: i for i, p in enumerate(sorted({p for group in lexicon.values() for p in group}), 2)}
    files = {r["clip_id"]: ROOT / r["audio"] for r in json.loads((RASA / "source.json").read_text())["rows"]}
    seen = {key: set() for key in ("clip_id", "text", "audio_sha256", "target_sha256")}
    data = {}
    with np.load(RASA / "bundle/codes.npz", allow_pickle=False) as store:
        for role, rows in splits.items():
            data[role] = []
            for r in rows:
                name = r["clip_id"]
                for key, values in seen.items():
                    if r[key] in values:
                        raise ValueError(f"Repeated {key} at {name}")
                    values.add(r[key])
                path = files[name]
                audio = sf.info(path)
                if (audio.channels, audio.samplerate) != (1, 24000) or hashlib.sha256(
                    path.read_bytes()
                ).hexdigest() != r["audio_sha256"]:
                    raise ValueError(f"Wrong source audio for {name}")
                codes = store[name]
                if (
                    hashlib.sha256(codes.tobytes()).hexdigest() != r["target_sha256"]
                    or codes.shape != ((audio.frames + FRAME - 1) // FRAME, 8)
                    or len(codes) != r["frames"]
                    or not np.issubdtype(codes.dtype, np.integer)
                    or codes.min() < 0
                    or codes.max() >= 2048
                ):
                    raise ValueError(f"Invalid Mimi codes for {name}")
                timing = r["timing"]
                gaps = timing["gaps"]
                if len(gaps) != len(r["groups"]) + 1 or min(gaps) < 0:
                    raise ValueError(f"Invalid gap timing for {name}")
                samples, weights = [gaps[0]], [1.0]
                for i, (word, phones, ds, qs) in enumerate(
                    zip(r["text"].split(), r["groups"], timing["samples"], r["peaks"], strict=True)
                ):
                    if not word or not phones or len(phones) != len(ds) or len(ds) != len(qs) or min(ds) <= 0:
                        raise ValueError(f"Invalid phone timing for {name}")
                    if not all(0 <= q <= 1 for q in qs):
                        raise ValueError(f"Invalid peak for {name}")
                    samples.extend([*ds, gaps[i + 1]])
                    weights.extend([*qs, 1.0])
                if sum(samples) != audio.frames:
                    raise ValueError(f"Duration sum mismatch for {name}")
                data[role].append(
                    Clip(
                        name,
                        r["text"],
                        tokenize(r["groups"], vocab),
                        torch.tensor(samples),
                        torch.tensor(weights, dtype=torch.float32),
                        torch.tensor(codes, dtype=torch.long),
                    )
                )
    return data, vocab, lexicon


def collate(clips, device):
    def padded(key, fill=0):
        return pad_sequence([getattr(c, key) for c in clips], batch_first=True, padding_value=fill).to(device)

    return padded("tokens"), padded("samples"), padded("confidence"), padded("codes", -100)
