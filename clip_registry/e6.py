"""Only stage evidence and hashes from authenticated, encrypted E6 events."""

import json
import re


def facts(event):
    snap = event["snapshot"]
    if not re.fullmatch("e6-[a-f0-9]{12}", snap) or event["run"] != "e6-preparation":
        raise ValueError("Invalid preparation snapshot")
    items = event["metrics"]["items"]
    if not 1 <= len(items) <= 200 or len({r["clip_id"] for r in items}) != len(items):
        raise ValueError("Bad decision chunk")
    for r in items:
        if r["decision"] == "hold" and r["flags"]:
            stage = "review"
        elif (
            r["decision"] == "candidate"
            and not r["flags"]
            and r["generation"]
            and r["audio_sha256"]
            and r["code_sha256"]
        ):
            stage = "encoded"
        else:
            raise ValueError("Inconsistent candidate evidence")
        evidence = {
            k: r[k]
            for k in (
                "stage",
                "original_flags",
                "recheck_flags",
                "flags",
                "code_sha256",
                "generation",
                "lead_ms",
                "trail_ms",
                "added_start_ms",
                "added_end_ms",
                "trim_start_ms",
                "trim_end_ms",
            )
        }
        evidence["transcript_category_approved"] = r.get("transcript_category_approved", False)
        for key in (
            "speaker_route",
            "training_slot",
            "identity_flags",
            "shared_pool_approved",
            "accepted_checks",
            "staged_generation",
            "staged_audio_sha256",
            "staged_code_sha256",
        ):
            if key in r:
                evidence[key] = r[key]
        yield (
            "scraped-hi",
            r["clip_id"],
            "B20261215_scraped_hi",
            snap,
            stage,
            "edges-v3" if r.get("staged_generation") else "edges-v2",
            r["source_sha256"],
            r["audio_sha256"],
            r["sentence_sha256"],
            None,
            r["duration_ms"],
            json.dumps(evidence),
        )
