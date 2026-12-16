"""Soft attention guidance, not a hard alignment or word-duration label.

Attention is [batch, heads, audio_queries, text_keys]. Audio BOS predicts frame
zero; EOS and right padding are excluded. Per-clip normalization by T*L follows
the pre-registered experiment; log its magnitude since it shrinks with text length.
"""
import torch


def guided_attention_loss(attentions, audio_lengths, text_lengths, bandwidth, *, per_row=False):
    terms = []
    for weights in attentions:
        for i, (t, l) in enumerate(zip(audio_lengths.tolist(), text_lengths.tolist(), strict=True)):
            audio = torch.arange(t, device=weights.device, dtype=weights.dtype) / t
            text = torch.arange(l, device=weights.device, dtype=weights.dtype) / l
            penalty = 1 - torch.exp(-((audio[:, None] - text[None]) ** 2) / (2 * bandwidth ** 2))
            cost = weights[i, :, :t, :l] * penalty
            # Each attention row sums to one. Sum over keys so long flat IPA
            # strings are not penalized less simply because they have more tokens.
            terms.append(cost.sum(-1).mean() if per_row else cost.mean())
    return torch.stack(terms).mean()
