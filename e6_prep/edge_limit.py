"""Final scraped Hindi edge policy. Preserve prior job snapshots and all SYSPIN files."""

from copy import deepcopy

POLICY = dict(target_ms=50, min_ms=30, max_ms=60, revision="scraped-hi-edges-v2")


class UnsafeEdge(ValueError):
    pass


def final_config(original):
    cfg = deepcopy(original)
    if cfg["batch"] != "scraped-hi":
        raise ValueError("Source mismatch")
    for name in ("lead_ms", "trail_ms"):
        cfg["quality"][name] = [POLICY["min_ms"], POLICY["max_ms"]]
    cfg["edge_policy"] = POLICY.copy()
    return cfg


def trimmed(row, lead, trail):
    if min(lead, trail) < 30 or lead % 10 or trail % 10:
        raise UnsafeEdge("short_or_unknown_edge")
    left, right = (24 * (x - 50) if x > 60 else 0 for x in (lead, trail))
    samples = row["samples"]
    n = samples - left - right
    if n < 48000 or n > 360000:
        raise UnsafeEdge("length_after_trim")
    ends = row["ctc_ends_samples"]
    if not ends or ends[-1] != samples:
        raise UnsafeEdge("alignment")
    new = [x - left for x in ends]
    new[-1] = n
    if any(a >= b for a, b in zip([0] + new[:-1], new)):
        raise UnsafeEdge("phone_at_cut")
    gaps = []
    for a, b in row["gaps"]:
        start, end = max(0, a - left), min(n, b - left)
        if end > start:
            gaps.append((start, end))
    pauses = []
    for p in row["pauses"]:
        a, b = max(0, round(24000 * p["start_s"]) - left), min(n, round(24000 * p["end_s"]) - left)
        if b - a >= 2400:
            pauses.append(dict(p, start_s=a / 24000, end_s=b / 24000))
    out = dict(
        row,
        samples=n,
        duration_s=n / 24000,
        ctc_ends_samples=new,
        gaps=gaps,
        pauses=pauses,
        edge_policy=POLICY.copy(),
        prior_audio_sha256=row["audio_sha256"],
        prior_code_sha256=row["code_sha256"],
        cut_samples=[left, right],
        lead_ms=lead - left // 24,
        trail_ms=trail - right // 24,
        training_ready=False,
    )
    return out
