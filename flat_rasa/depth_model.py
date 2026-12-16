"""Opt-in decoding for the Wikipedia experiments. Old checkpoints load strictly."""

import torch

from .model import BOS, CAP
from .position import PositionModel


def sample(logits, temperature=0.8, top_k=50, *, generator=None):
    if temperature < 0 or top_k < 1:
        raise ValueError("Expected nonnegative temperature and positive top_k")
    if temperature == 0:
        return logits.argmax(-1)
    k = min(top_k, logits.size(-1))
    values, indices = logits.topk(k, dim=-1)
    probabilities = (values.float() / temperature).softmax(-1)
    pick = torch.multinomial(probabilities.reshape(-1, k), 1, generator=generator)
    return indices.gather(-1, pick.reshape(*indices.shape[:-1], 1)).squeeze(-1)


class SamplingPositionModel(PositionModel):
    """E0 changes only selection of the first code. Zero temperature replays the parent."""

    @torch.inference_mode()
    def generate(self, x, *, temperature=0.0, top_k=50, generator=None):
        if temperature == 0:
            return super().generate(x)
        if self.training:
            raise RuntimeError("Use eval() before generation")
        memory = self.encode(x)
        prev = x.new_full((len(x), 1), BOS)
        lengths = x.new_zeros(len(x))
        states, weights, choices = [], [], []
        for t in range(CAP):
            h, a = self.decode(memory, x.eq(0), prev, True)
            z = h[:, -1:]
            b = sample(self.first(z), temperature, top_k, generator=generator)
            choices.append(b)
            states.append(z.clone())
            weights.append(a[:, :, -1:].clone())
            ends = self.stop(z)[:, 0, 0] >= 0
            lengths[(lengths == 0) & ends] = t + 1
            if lengths.min().item() > 0:
                break
            prev = torch.cat([prev, b], 1)
        first = torch.cat(choices, 1)
        pad = (
            torch.arange(first.size(1), device=x.device)[None, :]
            >= lengths.masked_fill(lengths == 0, CAP)[:, None]
        )
        detail = self.details(torch.cat(states, 1), first, pad).argmax(-1)
        codes = torch.cat([first.unsqueeze(2), detail], 2).masked_fill(pad.unsqueeze(-1), -1)
        return codes, torch.cat(weights, 2), lengths.eq(0)


def weighted_code_loss(logits, stop, y, weights):
    """Report raw per-book losses. Change only their contribution to the gradient."""
    from torch.nn import functional as F

    valid = y[:, :, 0].ne(-100)
    counts = valid.sum(1)
    errors = F.cross_entropy(logits.flatten(0, 2), y.flatten(), reduction="none").view_as(y)
    books = (errors.sum(1) / counts[:, None]).mean(0)
    last = valid & ~F.pad(valid[:, 1:], (0, 1))
    end = F.binary_cross_entropy_with_logits(stop, last.float(), reduction="none")
    eos = ((end * valid).sum(1) / counts).mean()
    weighted = (books * weights).sum() / weights.sum()
    return weighted + eos, books.detach(), eos.detach()


class PreviewModel(SamplingPositionModel):
    """Use the E0 preview seeds, independently of the training RNG."""

    def generate(self, x):
        gen = torch.Generator().manual_seed(self.preview_seed)
        self.preview_seed -= 1  # preview() calls train, then validation
        return super().generate(x, temperature=0.8, top_k=50, generator=gen)
