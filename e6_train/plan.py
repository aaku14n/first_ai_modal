"""Frozen E6 inputs and deterministic SYSPIN replay. No inference on import."""

import hashlib
import math
import random
from pathlib import Path
from statistics import fmean

PARENT = Path("artifacts/clean-tts/wiki-depth/e5/e5-main/round-30.pt")
PARENT_HASH = "569e51fdac64b0f9840511600c29a757d39885bd5fae13f58c702c351a996ccc"
SOURCE_HASH = "38863e418b5c7a5ed04f4a5a79e978c9eac755de42d67e975ecdf96b12ff647d"
ROUNDS = 20
HOLD = 17
WARMUP = 500
PEAK = 1.5e-4
FINAL = 1.5e-5
PATIENCE = 3
SCORE_EVERY = 5
BATCH = 16
LEGACY = 8
BASELINE = 40.4622681600157


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_parent(path):
    if Path(path).name != "round-30.pt" or digest(path) != PARENT_HASH:
        raise ValueError("Expected verified E5-main round 30")


def steps_per_round(n_old, n_new):
    if n_old < LEGACY or n_new < BATCH - LEGACY:
        raise ValueError("Insufficient distinct approved recordings")
    return max(math.ceil(n_old / LEGACY), math.ceil(n_new / (BATCH - LEGACY)))


def batches(old, new, epoch, seed=314159):
    if len(set(old) | set(new)) != len(old) + len(new):
        raise ValueError("Duplicate clip in mixed training data")
    rng = random.Random(seed + epoch)

    def cycle(items, size):
        order = sorted(items)
        rng.shuffle(order)
        cursor = 0
        while True:
            yield [order[(cursor + i) % len(order)] for i in range(size)]
            cursor = (cursor + size) % len(order)

    a, b = cycle(old, LEGACY), cycle(new, BATCH - LEGACY)
    for _ in range(steps_per_round(len(old), len(new))):
        group = next(a) + next(b)
        rng.shuffle(group)
        yield group


def rate(step, per_round):
    if not 1 <= step <= ROUNDS * per_round or HOLD * per_round <= WARMUP:
        raise ValueError("Invalid update schedule")
    if step <= WARMUP:
        return PEAK * step / WARMUP
    if step <= HOLD * per_round:
        return PEAK
    t = (step - HOLD * per_round) / ((ROUNDS - HOLD) * per_round)
    return FINAL + (PEAK - FINAL) * (1 + math.cos(math.pi * t)) / 2


def panel(rows, expected):
    if len(rows) != 15 or len(set(expected)) != 15 or {x["clip_id"] for x in rows} != set(expected):
        raise ValueError("Use all 15 frozen SYSPIN validation prompts")
    for row in rows:
        if not 0 <= row["cer"] <= 100 or not math.isfinite(row["offset"]) or type(row["cap"]) is not bool:
            raise ValueError("Invalid speech result")
    return dict(
        cer=fmean(x["cer"] for x in rows),
        caps=sum(x["cap"] for x in rows),
        mae=fmean(abs(x["offset"]) for x in rows),
        early=sum(x["offset"] < 0 for x in rows),
        late=sum(x["offset"] > 1 for x in rows),
        stalls=sum(x["stalls"] for x in rows),
    )


def ranking(result):
    return result["caps"], result["cer"], result["mae"]


def selection(history):
    if not history or [x["epoch"] for x in history] != list(
        range(SCORE_EVERY, history[-1]["epoch"] + 1, SCORE_EVERY)
    ):
        raise ValueError("Missing speech results cannot count against patience")
    best = min(history, key=ranking)
    stale = (history[-1]["epoch"] - best["epoch"]) // SCORE_EVERY
    return best, stale, stale >= PATIENCE or history[-1]["epoch"] >= ROUNDS


def verdict(result, speakers, latency, identity_listened, expected_speakers):
    if not expected_speakers or set(speakers) != set(expected_speakers):
        return "incomplete"
    for metrics in speakers.values():
        if (
            not 0 <= metrics["cer"] <= 100
            or not -1 <= metrics["similarity"] <= 1
            or not -1 <= metrics["syspin_similarity"] <= 1
        ):
            return "incomplete"
    if result["cer"] > BASELINE + 3 or any(x.get("sounds_like_syspin") is True for x in speakers.values()):
        return "scratch_comparison_required"
    if not identity_listened or any(x.get("sounds_like_syspin") is not False for x in speakers.values()):
        return "listening_required"
    if len(latency) < 3 or any(x["stalls"] or x["p95_ms"] > 60 or not 0 < x["p95_ms"] for x in latency):
        return "latency_hold"
    if result["cer"] > 40.5 or result["caps"] or result["stalls"]:
        return "speech_hold"
    return "pass"
