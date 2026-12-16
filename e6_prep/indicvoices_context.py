"""Build a private metadata snapshot on the secure host. No audio or model loads."""

import argparse
import os
from pathlib import Path

from e5_prep.storage import encode, sha

from .catalog import legacy
from .plan import OLD, ROOT, read, sentence


def build(index, additions, median, *, staging_only=False):
    from .exclusions import DIGESTS

    job = read(ROOT / "job.json")
    if sha(encode(job)) != read(ROOT / "plan.json")["snapshot"]:
        raise ValueError("Intake changed")
    catalog = read(ROOT / "training-ready-report.json")
    index = sorted(index, key=lambda x: x["clip_id"])
    if (catalog.get("pending") and not staging_only) or sha(encode(index)) != catalog["index_sha256"]:
        raise ValueError("Resolve pending delivery and refresh prior index first")
    old = read(OLD / "source.json")["rows"]
    test = read(OLD.parent / "reserved-local/source.json")
    if len(test) != 20 or {r["clip_id"] for r in test} != set(read(OLD / "filtered-split.json")["test"]):
        raise ValueError("Missing test protection")
    texts = {sentence(r["text_original"]) for r in old + test}
    texts.update(sentence(r["text"]) for r in job["rows"] + read(ROOT / "held-out.json"))
    seen = {k: set(v) for k, v in job["seen"].items()}
    seen["pcm_sha256"] = set()
    known = {r["clip_id"] for r in old if r["split"] == "train"}
    for row in additions:
        texts.add(sentence(row["text_norm"]))
        for k in seen:
            seen[k].add(row[k])
        if row["split"] == "train":
            known.add(row["clip_id"])
    if known != {r["clip_id"] for r in index} or len(index) != len(known):
        raise ValueError("Missing delivered clip metadata")
    if not 0 < median < float("inf") or not DIGESTS:
        raise ValueError("Missing alignment baseline or exclusions")
    return dict(
        codec=job["codec"],
        vocab=job["vocab"],
        ctc_median=median,
        prior_index=[] if staging_only else index,
        staging_only=staging_only,
        prior_text_hashes=sorted(texts),
        seen={k: sorted(v) for k, v in seen.items()},
        blocked_sha256=sorted(DIGESTS),
    )


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior-index", type=Path)
    cli.add_argument("--additional-rows", type=Path, action="append", default=[])
    cli.add_argument("--ctc-median", type=float, required=True, help="Verified per-phone loss baseline")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    result = build(
        read(args.prior_index) if args.prior_index else legacy(),
        (row for file in args.additional_rows for row in read(file)),
        args.ctc_median,
    )
    with args.output.open("xb") as dest:
        dest.write(encode(result))
