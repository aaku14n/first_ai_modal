"""E2c: per-update detached scaling and reproducible matched speech probes."""

import copy

import numpy as np
import torch

from .model import SEED, batch

ROUNDS = 30
RATIO = 0.075
EVERY = 5
COUNT = 15


def scale(code, position):
    """0.075 of unpenalized loss is 6.9767% of the combined objective."""
    w = RATIO * code.detach() / (position.detach() + 1e-8)
    return w, w * position


@torch.inference_mode()
def paired_codes(m, items, keys, folder, n):
    # Five at a time so the first five are bit-identical to the regular previews.
    assert len(set(keys)) == len(keys) == COUNT
    p = copy.deepcopy(m).cpu().eval()
    result = {"oracle": {}, "free": {}}
    for start in range(0, COUNT, 5):
        subset = keys[start : start + 5]
        x, y = batch(items, subset, "cpu")
        for mode, ref in [("oracle", y[:, :, 0]), ("free", None)]:
            seq, _, _ = p.generate(x, real_first=ref, seed=SEED + start + 1)
            for k, out in zip(subset, seq, strict=True):
                a = out[out[:, 0] >= 0]
                assert a.shape[1] == 4 and len(a) > 0
                if mode == "oracle":
                    assert torch.equal(a[:, 0], items[k][1][:, 0])
                result[mode][k] = a.numpy().astype("int16")
    for mode, arrays in result.items():
        prefix = "pred" if mode == "free" else "oracle"
        with np.load(folder / f"{prefix}-{n}.npz") as base:
            for key in keys[:5]:
                np.testing.assert_array_equal(base[key], arrays[key])
        np.savez_compressed(folder / f"{mode}15-{n}.npz", **arrays)
