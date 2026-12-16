"""Reconcile read-back receipts with both candidate groups without accessing audio."""

import os
from collections import Counter
from pathlib import Path

from e4_cloud.store import digest

from .launch_recheck import BASE, PARTS, PREV, snapshot
from .plan import read, save, table


def validate(before, after):
    if (
        before["clip_id"] != after["clip_id"]
        or any(before[k] != after[k] for k in ("section", "speaker", "text_punct"))
        or before["flags"] != [after["review_group"]]
    ):
        raise ValueError("Changed identity or transcript")
    if after["flags"]:
        return "review"
    if not (30 <= after["lead_ms"] <= 80 and 100 <= after["trail_ms"] <= 250):
        raise ValueError("Unresolved timing")
    if not 0 <= after["recheck_cer"] <= 10 and not before.get("review_proof"):
        raise ValueError("Unresolved transcript")
    left, right = after["added_ms"] or (0, 0)
    if (
        min(left, right) < 0
        or after["samples"] != before["samples"] + 24 * (left + right)
        or after["samples"] > 360000
    ):
        raise ValueError("Bad length")
    if left + right:
        if before["flags"] != ["edge_review"] or after["audio_sha256"] == before["audio_sha256"]:
            raise ValueError("Unverified padding")
        return "padded"
    if any(before[k] != after[k] for k in ("audio_sha256", "code_sha256")):
        raise ValueError("Reused content drift")
    return "reused"


def report(loc):
    os.umask(0o077)
    meta = read(loc / "finished.json")
    receipt = read(loc / "receipts.json")
    proof = receipt["objects"]
    state = read(loc / "status.json")
    if not (
        read(loc / "released.json")["verified"]
        and receipt["verified_on_worker"]
        and state["finished"]
        and state["stage"] in ("review", "complete")
        and set(PARTS) <= set(proof)
        and all(proof[k]["sha256"] == state["backups"][k] for k in PARTS + ["results"])
        and digest(loc / "results.json") == proof["results"]["sha256"]
    ):
        raise ValueError("Incomplete upload")
    src = {x["clip_id"]: x for x in snapshot()["rows"]}
    data = read(loc / "results.json")
    rows = data["rows"]
    if {r["clip_id"] for r in rows} != set(src) or len(rows) != len(src) or data["published"] != 0:
        raise ValueError("Duplicate or missing results")
    eligible = []
    decisions = []
    for r in rows:
        k = r["clip_id"]
        original = src[k]
        action = validate(original, r)
        part = "part-%03d" % r["section"]
        kept = action != "review"
        if kept:
            eligible.append(r)
        decisions.append(
            dict(
                clip_id=k,
                group=r["review_group"],
                result=action,
                issues="|".join(r["flags"]),
                speaker=r["speaker"],
                original_seconds=original["samples"] / 24000,
                seconds=r["samples"] / 24000,
                added_ms=sum(r["added_ms"] or []),
                before_cer=original["cer"],
                after_cer=r["recheck_cer"],
                supplied=r["text_punct"],
                recognized=r["recheck_hypothesis"],
                section=part,
                encrypted_generation=proof[part]["generation"] if kept else "",
                training_ready=False,
            )
        )
    counts = Counter(r["result"] for r in decisions)
    if (
        any(counts[k] != state[k] for k in ("reused", "padded", "review"))
        or len(eligible) != state["encoded"]
    ):
        raise ValueError("Counter mismatch")
    first = [r for r in read(PREV / "results.json") if not r["flags"]]
    combined = first + eligible
    if len({r["clip_id"] for r in combined}) != len(combined):
        raise ValueError("Duplicate cleared ID")
    groups = {
        g: dict(Counter(r["result"] for r in decisions if r["group"] == g))
        for g in sorted({r["group"] for r in decisions})
    }
    summary = dict(
        clips=len(rows),
        sections=len(PARTS),
        root=meta["root"],
        counts=dict(counts),
        groups=groups,
        new_candidates=len(eligible),
        new_seconds=sum(r["samples"] for r in eligible) / 24000,
        total_candidates=len(combined),
        total_seconds=sum(r["samples"] for r in combined) / 24000,
        held=6570 - len(combined),
        published=0,
        training_ready=False,
    )
    table(loc / "decisions.csv", decisions, list(decisions[0]))
    table(loc / "review.csv", [r for r in decisions if r["result"] == "review"], list(decisions[0]))
    table(
        loc / "candidates.csv",
        [
            dict(
                clip_id=r["clip_id"],
                source="first" if not r.get("review_group") else "recheck",
                section=r["section"],
                speaker=r["speaker"],
                seconds=r["samples"] / 24000,
                audio_sha256=r["audio_sha256"],
                code_sha256=r["code_sha256"],
            )
            for r in combined
        ],
        ["clip_id", "source", "section", "speaker", "seconds", "audio_sha256", "code_sha256"],
    )
    save(loc / "summary.json", summary)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    run = parser.parse_args().run
    if Path(run).name != run or run in (".", ".."):
        raise ValueError("Run name only")
    print(report(BASE / run))
