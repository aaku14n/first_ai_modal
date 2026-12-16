"""Additional audio-only E2b training examples. No ASR or text features enter the depth pass."""

import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from .model import SEED, WIDTH
from .prepare import BASE, digest
from .settings import ROOT

WEIGHTS = [1.0, 0.5, 0.5, 0.5]
POSITION_WEIGHT = 0.1


def load_extra(wiki):
    rows = json.loads((BASE / "source.json").read_text())["rows"]
    held = [r for r in rows if r["split"] != "train"]
    excluded = {r["audio_sha256"] for r in held}
    excluded_raw = {r["source_hash"] for r in held}
    assert len(held) == 299 and len(wiki) == 472
    codec = json.loads((ROOT / "artifacts/mimi/receipt.json").read_text())["sha256"]
    data, manifest = [], []
    for r in rows:
        if r["split"] != "train":
            continue
        key = r["clip_id"]
        sha = r["audio_sha256"]
        assert key.startswith("HIN_M_") and sha not in excluded and r["source_hash"] not in excluded_raw
        path = BASE / "codes" / (sha + ".npy")
        receipt = json.loads(path.with_suffix(".json").read_text())
        assert (
            receipt["codec"]["sha256"] == codec
            and receipt["sha"] == digest(path)
            and receipt["source"] == sha
        )
        a = np.load(path, allow_pickle=False)
        assert a.shape == ((r["samples"] + 1919) // 1920, 8) and 0 <= a.min() <= a.max() < 2048
        a = a[:, :4].copy()
        if key not in wiki:
            data.append(a)
        manifest.append(
            dict(
                clip_id=key,
                frames=len(a),
                sha=hashlib.sha256(a.tobytes()).hexdigest(),
                use="joint" if key in wiki else "audio_only",
            )
        )
    assert len(data) == 2200 and len({r["clip_id"] for r in manifest}) == 2672
    return torch.from_numpy(np.concatenate(data)).long(), manifest


def frame_batches(frames, n):
    # Cover every additional frame once. No utterance-length limit in this independent pass.
    g = torch.Generator().manual_seed(SEED + n)
    return frames[torch.randperm(len(frames), generator=g)].tensor_split(59)


def update_depth(depth, frames, book_weights, share, chunk_size=1024, *, context=None):
    """Backpropagate only through the frame decoder, with no sentence state or recorded future."""
    total = book_weights.new_zeros(3)
    if context is not None:
        assert context.shape == (len(frames), WIDTH) and not context.requires_grad
    for offset in range(0, len(frames), chunk_size):
        a = frames[offset : offset + chunk_size]
        h = (
            book_weights.new_zeros((len(a), WIDTH))
            if context is None
            else context[offset : offset + len(a)].to(book_weights.device)
        )
        logits = depth(h, a[:, :3])
        ce = F.cross_entropy(logits.transpose(1, 2), a[:, 1:], reduction="none")
        loss = ce.sum(0) / len(frames)
        (share * (loss * book_weights[1:]).sum() / book_weights.sum()).backward()
        total += loss.detach()
    return total


def joint_loss(logits, stop, y, weights, share):
    """Book 1 and stopping see only Wikipedia. Reserve a fraction of each detail weight for audio-only."""
    valid = y[:, :, 0].ne(-100)
    lengths = valid.sum(1)
    ce = F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").view_as(y)
    books = (ce.sum(1) / lengths[:, None]).mean(0)
    last = valid & ~F.pad(valid[:, 1:], (0, 1))
    end = F.binary_cross_entropy_with_logits(stop, last.float(), reduction="none")
    eos = ((end * valid).sum(1) / lengths).mean()
    code = (books[0] * weights[0] + (1 - share) * (books[1:] * weights[1:]).sum()) / weights.sum()
    return code + eos, books.detach(), eos.detach()
