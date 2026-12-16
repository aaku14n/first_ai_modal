"""E5 settings for the A40. R39 is a comparison reference only. Importing this file never starts a worker."""

from math import ceil, cos, pi

PARENT = {
    "initialization": "e4_r39",  # Legacy telemetry reader only.
    "checkpoint": "artifacts/syspin-hi-f-10h-e4/e5-resume/restored/checkpoint.pt",
    "sha256": "7d6fa22ec6be209704d8acd1bbb2ba4a0d5b3ce330c3a3ffab44f2acd35c3004",
    "parent_round": 39,
    "validation_book1": 3.3462320645650228,
}
DATA = {
    "shared_index_sha256": "cc80aa466c0aa3b4380e81ab0bafaed3fd10d03d6e0327ed356bc4515076de5e",
    "train": 11628,
    "validation": 120,
    "test": 20,
    "new_held": 1198,
    "sample_rate": 24000,
    "frame_samples": 1920,
    "codebooks_stored": 8,
    "quiet_min_ms": 100,
    "punctuation_source": "protected_gaps",
    "infer_commas_from_gaps": True,
    "add_missing_final_mark": True,
    "seed": 314159,
}
MARKS = (",", "।", "?", "!")
EXTRA = MARKS + tuple(f"<r{i}>" for i in range(10))
MODEL = {
    "lookahead_positions": 8,
    "speaker_slots": 16,
    "style_slots": 8,
    "sentence_slots": 4,
    "speaker_id": 0,
    "style_id": 0,
    "focus_stop": True,
    "comma_dropout": 0.12,
    "sentence_dropout": 0.20,
    "dropout": 0.2,
    "position_weight": 0.1,
    "layer_weights": [1, 0.5, 1, 1],
}
BATCH = 16
ROUNDS = 40
PER_ROUND = ceil(DATA["train"] / BATCH)
UPDATES = ROUNDS * PER_ROUND
WARMUP = 1000
PEAK = 3e-4
FINAL = 3e-5
TRAIN = {
    "batch": BATCH,
    "rounds": ROUNDS,
    "updates_per_round": PER_ROUND,
    "max_updates": UPDATES,
    "warmup": WARMUP,
    "peak": PEAK,
    "final": FINAL,
    "schedule": "cosine",
    "weight_decay": 0.05,
    "clip_norm": 10,
    "clip_after_warmup_fraction": 0.8,
    "raised_clip_norm": 20,
    "patience": 6,
    "device": "cuda",
    "tf32": True,
    "forward_dtype": "bfloat16",
    "loss_dtype": "float32",
    "selection": "validation_book1 + mean(validation_books_2_to_last)",
    "extra_checkpoint": "best-book1.pt",
}
EVAL = {
    "rounds": [5, 10, 15, 20, 25, 30, 35, 40, "best"],
    "panel": 15,
    "question_pairs": 30,
    "comma_count": 50,
    "seeds": [314159, 315159, 316159],
    "focus_stop_slack": 0.5,
    "candidate_temperature": 0.6,
    "top_k": 20,
    "detail_mode": "greedy",
    "language": "hi",
    "max_new_tokens": 440,
    "no_repeat_ngram_size": 3,
    "repetition_penalty": 1.1,
    "compression_ratio_threshold": 2.4,
    "cap_cer_pct_per_clip": 100,
    "stream_cer_max": 57,
    "tf_cer_max": 62,
    "oracle_greedy_cer_max": 57,
    "length_mae_max_s": 0.8,
    "frame_caps_max": 0,
    "loops_max": 0,
}


def architecture(books, width, depth):
    peak = 2e-4 if width >= 320 else PEAK
    return dict(
        books=books,
        width=width,
        depth=depth,
        goals=dict(stream_cer_max=45, tf_cer_max=50, oracle_greedy_cer_max=45) if books == 8 else {},
        targets="staged8.npz" if books == 8 else "targets4.npz",
        weights=MODEL["layer_weights"] + [0.5] * (books - 4),
        warmup=WARMUP,
        peak=peak,
        final=2e-5 if width >= 320 else FINAL,
        initialization="fresh",
    )


ARMS = {"e5-base": architecture(4, 192, 2), "e5-main": architecture(8, 320, 4)}


def learning_rate(update: int, arm="e5-base") -> float:
    """One-based optimizer updates, independent of the parent's update counter."""
    if not 1 <= update <= UPDATES:
        raise ValueError("E5 update outside schedule")
    spec = ARMS[arm]
    warmup, peak, final = spec["warmup"], spec["peak"], spec["final"]
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (UPDATES - warmup)
    return final + (peak - final) * 0.5 * (1 + cos(pi * progress))


def inventory(parent: dict[str, int]) -> dict[str, int]:
    """Append markers without moving a single E4 id. Padding zero stays implicit."""
    if (
        parent.get(" ") != 1
        or sorted(parent.values()) != list(range(1, 81))
        or set(parent).intersection(EXTRA)
    ):
        raise ValueError("Unexpected E4 inventory")
    return {**parent, **{token: len(parent) + i for i, token in enumerate(EXTRA, 1)}}
