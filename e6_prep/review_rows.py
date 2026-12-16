"""Stable CSV revision binding for review decisions. No dashboard or audio dependency."""

import csv
from .plan import sha, encode


def review_rows(loc):
    with (loc / "review.csv").open(encoding="utf-8-sig") as f:
        rows = {int(r["number"]): r for r in csv.DictReader(f)}
    rev = sha(
        encode(
            [
                (n, r["clip_id"], r["source_sha256"], r["flags"], r["text"], r["heard"])
                for n, r in rows.items()
            ]
        )
    )
    return rows, rev


def review_set(loc, events):
    from .plan import read

    path = loc / "revisit.json"
    if not path.exists():
        return []
    info = read(path)
    by_number = {v["number"]: v for v in events}
    numbers = info["numbers"]
    if len(set(numbers)) != len(numbers) or info["binding"] != sha(encode([by_number[n] for n in numbers])):
        raise ValueError("Changed review request")
    return numbers
