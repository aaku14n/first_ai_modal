"""Vectorized reference for the single-string CharacterFrames model.

Masks both convolution stages and weights each utterance equally. The existing
single-clip and trio runners remain unchanged so their results can be audited.
"""
import math
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


def batched_frames(model, sequences, targets=None, *, pad_id=0, pad_value=0.0, timing_targets=None,
                   fixed_training_grid=False, frame_conditioner=None, predict_rows=None):
    """Return packed spectra, predicted lengths, valid frame mask and per-row losses.

    Omit targets for text-only inference. ID zero is a real space, so padding
    must use the supplied sequence lengths, never token equality.
    """
    if not sequences or any(x.ndim != 1 or not len(x) for x in sequences):
        raise ValueError('One or more nonempty token sequences required')
    device = sequences[0].device
    ids = pad_sequence(sequences, batch_first=True, padding_value=pad_id)
    lengths = torch.tensor([len(x) for x in sequences], device=device)
    valid = torch.arange(ids.size(1), device=device)[None] < lengths[:, None]
    h = model.chars(ids).transpose(1, 2)
    for op in model.context:
        h = op(h.masked_fill(~valid[:, None], 0.0))
    ctx = h.transpose(1, 2).masked_fill(~valid[:, :, None], 0.0)
    counts = F.softplus(model.length(ctx.detach()).squeeze(-1) + 3.)
    predicted = counts.masked_fill(~valid, 0.0).sum(1)
    if targets is None:
        frames = predicted.round().clamp(2, 2048).long()
        width = int(frames.max())
    else:
        if len(targets) != len(sequences) or any(
            t.ndim != 2 or not len(t) or t.size(1) != model.head[-2].out_features for t in targets
        ):
            raise ValueError('Expected one nonempty target matching the model output bins per sequence')
        width = max(len(t) for t in targets)
        frames = torch.tensor([len(t) for t in targets], device=device)
    time = torch.arange(width, device=device)
    mask = time[None] < frames[:, None]
    if fixed_training_grid and (targets is None or timing_targets is None):
        raise ValueError("Fixed alignment requires training targets")
    if predict_rows is not None and (not fixed_training_grid or predict_rows.shape != lengths.shape or predict_rows.dtype != torch.bool):
        raise ValueError("Scheduled replacement requires a training grid and one boolean per utterance")
    if timing_targets is not None:
        from .learned_grid import positions, timing_objective

        if targets is None or len(timing_targets) != len(sequences) or any(
            q.shape != seq.shape for q, seq in zip(timing_targets, sequences, strict=True)
        ):
            raise ValueError("Timing labels must match the training text")
        goal = pad_sequence(timing_targets, batch_first=True)
        weights = model.proportions(ctx)
        alignment = timing_objective(weights, valid, goal)
        # The fixed grid is a training control. Inference always uses predicted positions.
        grid = goal.masked_fill(~valid, 1.0) if fixed_training_grid else weights
        if predict_rows is not None:
            grid = torch.where(predict_rows[:, None], weights, grid)
        x = positions(grid.detach(), valid, frames, time)
    elif hasattr(model, "frame_positions"):
        x = model.frame_positions(ctx, valid, frames, time)
    else:
        x = (time + .5) * (lengths.float() / frames.float())[:, None] - .5
    left = x.floor().long()
    frac = (x - left).unsqueeze(-1)

    def gather(pos):
        indices = torch.minimum(pos.clamp_min(0), lengths[:, None] - 1)
        return ctx.gather(1, indices.unsqueeze(-1).expand(-1, -1, ctx.size(-1)))

    phase = frac * torch.arange(1, 5, device=device) * 2 * math.pi
    pair = gather(left) * (1 - frac) + gather(left + 1) * frac
    packed = torch.cat((pair, phase.cos(), phase.sin()), dim=-1)
    if frame_conditioner is not None:
        packed = frame_conditioner(packed, mask)
    spectra = (model.head(packed) / 8).masked_fill(~mask[:, :, None], 0.)
    if targets is None:
        return spectra, predicted, mask, None
    target = pad_sequence(targets, batch_first=True, padding_value=pad_value)
    a = spectra * 8
    b = target.masked_fill(~mask[:, :, None], 0.) * 8
    errors = (a - b).square() + .12 * (a.square() - b.square()).square()
    acoustic = errors.mean(-1).sum(1) / frames
    duration = (predicted / frames - 1).square()
    terms = torch.stack((acoustic + duration, acoustic, duration), dim=1)
    if timing_targets is not None:
        terms = torch.cat([terms, alignment[:, None]], dim=1)
    return spectra, predicted, mask, terms
