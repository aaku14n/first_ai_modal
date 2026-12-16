"""E2d audio-only depth context. Preserve E2c's exact order of shuffled frames."""

import torch
from torch.nn.utils.rnn import pad_sequence

from .model import BOS, WIDTH, positions


@torch.no_grad()
def audio_context(model, frames, manifest, group_size=32):
    """Use the round-start model without dropout, cross-attention, labels or future audio."""
    lengths = [r["frames"] for r in manifest if r["use"] == "audio_only"]
    assert all(n > 0 for n in lengths) and sum(lengths) == len(frames)
    device = next(model.parameters()).device
    clips = frames.split(lengths)
    order = sorted(range(len(clips)), key=lengths.__getitem__)
    states = [None] * len(clips)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), group_size):
            idx = order[start : start + group_size]
            batch = pad_sequence([clips[i] for i in idx], batch_first=True)
            prev = torch.full_like(batch, BOS)
            prev[:, 1:] = batch[:, :-1]
            t = prev.size(1)
            # Extra clips can exceed the 188-frame generation limit.
            mask = torch.ones((t, t), dtype=torch.bool, device=device).triu(1)
            q = model.history(prev.to(device))
            q = model.temporal(q + positions(t, q), src_mask=mask)
            h = model.frames(q, src_mask=mask).cpu()
            for j, i in enumerate(idx):
                states[i] = h[j, : lengths[i]]
    finally:
        model.train(was_training)
    result = torch.cat(states)
    assert result.shape == (len(frames), WIDTH) and torch.isfinite(result).all()
    return result
