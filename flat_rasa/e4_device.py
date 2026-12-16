"""E4 device and reproducibility policy."""

import random
from contextlib import nullcontext

import numpy as np
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def initialize(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16")
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def precision(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16) if torch.device(device).type == "cuda" else nullcontext()
    )


def peak_memory():
    if DEVICE == "cuda":
        return torch.cuda.max_memory_allocated()
    return torch.mps.driver_allocated_memory() if DEVICE == "mps" else 0


def rng_state():
    if DEVICE == "cuda":
        return torch.cuda.get_rng_state()
    return torch.mps.get_rng_state() if DEVICE == "mps" else torch.get_rng_state()


def clear():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    elif DEVICE == "mps":
        torch.mps.empty_cache()
