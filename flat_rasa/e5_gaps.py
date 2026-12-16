"""Exact sample counts for phone and mark positions in 80 ms frames."""

import numpy as np
import torch

from .e4_gaps import FRAME, split_spans


def guidance(row):
    ids = np.asarray(row["phone_ids"])
    ends = row["ctc_ends_samples"]
    gaps = row["gaps"]
    if not ends or ends[-1] != row["samples"] or min(np.diff([0] + ends)) <= 0:
        raise ValueError("Invalid CTC bounds")
    cols = np.flatnonzero((ids > 1) & (ids <= 80))
    grid = np.zeros(((ends[-1] + FRAME - 1) // FRAME, len(ids)), np.int32)
    expected = np.minimum(FRAME, ends[-1] - np.arange(len(grid)) * FRAME)

    def assign(col, a, b):
        for f in range(a // FRAME, (b - 1) // FRAME + 1):
            size = min(b, (f + 1) * FRAME) - max(a, f * FRAME)
            if col is None:
                expected[f] -= size
            else:
                grid[f, col] += size

    for col, ranges in zip(cols, split_spans(ends, gaps), strict=True):
        for a, b in ranges:
            assign(col, a, b)
    marks = {ends[m["after_phone"] - 1]: m for m in row["marks"]}
    for m in marks.values():
        if ids[m["column"]] not in (81, 82, 83, 84) or ids[m["column"] + 1] != 1:
            raise ValueError("Mark outside word end")
        m["pause_ms"] = 0
    for a, b in gaps:
        match = [m for t, m in marks.items() if a <= t <= b]
        if len(match) > 1:
            raise ValueError("Pause crosses multiple word ends")
        if match:
            match[0]["pause_ms"] += (b - a) / 24
        assign(match[0]["column"] if match else None, a, b)
    if (
        not np.array_equal(grid.sum(1), expected)
        or np.any(grid.sum(0)[cols] <= 0)
        or np.any(grid[:, ids == 1])
        or np.any(grid < 0)
    ):
        raise ValueError("Timing conservation failed")
    return torch.from_numpy(grid.astype(np.float32) / FRAME)
