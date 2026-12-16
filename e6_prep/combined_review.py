"""Consolidated clip decisions and an offline, on-demand source listening view."""

import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from e4_cloud.store import digest
from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .edge_limit import POLICY
from .launch_recheck import BASE, PREV, inputs
from .padding import PAD_POLICY, add_ms
from .plan import CONFIG, ROOT, read, save, sentence, table
from .shared_pool import POOL, SLOT, qualifies


def checked(folder):
    refs = read(folder / "receipts.json")["objects"]
    if (
        not read(folder / "released.json")["verified"]
        or digest(folder / "results.json") != refs["results"]["sha256"]
    ):
        raise ValueError("Unverified run")
    return read(folder / "results.json")


def listening_plan(eligible, pairs):
    """One fixed shortlist per voice group, shared between all relevant comparisons."""
    groups = {}
    for r in eligible:
        groups.setdefault((r["source"], r["speaker"]), []).append(r)
    examples = {}
    comparisons = []
    for pair in sorted(pairs, key=lambda x: -x["similarity"]):
        keys = [tuple(pair[k]) for k in ("left", "right")]
        if any(k not in groups for k in keys):
            continue  # a held-only label cannot be promoted by the listening review
        for key in keys:
            if key not in examples:
                ranked = sorted(
                    groups[key], key=lambda r: (not r["audit"], -r["speaker_similarity"], r["number"])
                )
                examples[key] = [r["number"] for r in ranked[:3]]
        comparisons.append(dict(pair, numbers=[examples[k] for k in keys]))
    samples = {r["number"] for r in eligible if r["audit"]}
    numbers = {n for ns in examples.values() for n in ns}
    return comparisons, dict(
        sample_numbers=sorted(samples),
        speaker_pairs=len(comparisons),
        speaker_groups=len(examples),
        incomplete_groups=sum(len(ns) < 3 for ns in examples.values()),
        voice_numbers=sorted(numbers),
        unique_listening_clips=len(numbers | samples),
    )


def combine(folder):
    meta = read(folder / "finished.json")
    parent = BASE / meta["parent"]
    before = checked(PREV)
    mid = checked(parent)
    job = checked(folder)
    pad = meta.get("pad_all", False)
    source = inputs(parent, pad)
    if (
        meta["mode"] != "quality"
        or job["policy"] != (PAD_POLICY if pad else POLICY)
        or sha(encode(source)) != meta["source"]
    ):
        raise ValueError("Version mismatch")
    proofs = {r["clip_id"]: r for r in source["rows"]}
    voice_receipt = digest(PREV / "voices.json")
    if voice_receipt != read(PREV / "receipts.json")["objects"]["voices"]["sha256"]:
        raise ValueError("Voice evidence changed")
    voices = read(PREV / "voices.json")
    turns = {r["clip_id"]: voices.get(str(i)) for i, r in enumerate(before)}
    pool_approved = pad and (folder / "shared-pool-decision.json").exists()
    cfg = read(CONFIG)["speakers"]
    if pool_approved and read(folder / "shared-pool-decision.json") != dict(
        source=meta["source"],
        voice_receipt=voice_receipt,
        allow_identity_only=True,
        slot=SLOT,
        speaker_id=POOL,
        training_ready=False,
    ):
        raise ValueError("Wrong approval scope")
    refs = read(folder / "receipts.json")["objects"]
    fix = {r["clip_id"]: r for r in mid["rows"]}
    screened = {r["clip_id"]: r for r in job["rows"]}
    if len(screened) != len(source["rows"]) or set(screened) != {r["clip_id"] for r in source["rows"]}:
        raise ValueError("Candidate mismatch")
    original = {r["clip_id"]: r for r in read(ROOT / "job.after-review.json")["rows"]}
    approvals = {x["clip_id"] for x in source["rows"] if x.get("transcript_category_approval")}
    records = []
    for idx, r in enumerate(sorted(before, key=lambda x: x["clip_id"]), 1):
        k = r["clip_id"]
        src = original[k]
        ref = src["ref"]
        revised = fix.get(k)
        f = screened.get(k)
        stage = "quality" if f else "recheck" if revised else "first"
        issue = list((f or revised or r)["flags"])
        if not r["has_codes"] and "codes_missing" not in issue:
            issue.append("codes_missing")
        if not f and not issue:
            issue = ["stage_check"]
        path = None
        generation = None
        staged = None
        shared = False
        if pad:
            if (
                not f
                or f.get("staged_section") != r["section"]
                or not f.get("code_sha256")
                or not f.get("audio_sha256")
            ):
                raise ValueError("Missing padded backup")
            staged = f"padded-{f['staged_section']:03d}"
            if f["added_ms"] != add_ms(*f["before_ms"]) or any(
                n + extra - cut / 24 != out or not 50 <= out <= 60 or cut != (n - 50) * 24 * (n > 60)
                for n, extra, cut, out in zip(
                    f["before_ms"],
                    f["added_ms"],
                    f["cut_samples"],
                    [f["lead_ms"], f["trail_ms"]],
                    strict=True,
                )
            ):
                raise ValueError("Padding drift")
            if r["has_codes"] and f["samples"] != r["samples"] + 24 * sum(f["added_ms"]) - sum(
                f["cut_samples"]
            ):
                raise ValueError("Sample count drift")
            if not set(proofs[k]["flags"]) <= set(issue):
                raise ValueError("Independent flag missing")
            shared = pool_approved and qualifies(issue, r, turns[k], cfg)
        identity_flags = list(issue) if shared else []
        if shared:
            issue = []
        if not issue:
            if not (
                30 <= f["lead_ms"] <= 60
                and 30 <= f["trail_ms"] <= 60
                and f["peak_db"] <= -1
                and (shared or f["speaker_purity"] >= 0.85)
                and f["speaker"] == src["speaker"]
            ):
                raise ValueError("Quality drift")
            part = staged if shared else f"part-{f['section']:03d}"
            generation = refs[part]["generation"]
            path = meta["root"] + part + ".enc"
        result = f or {}
        added = result["added_ms"] if pad else (revised or {}).get("added_ms") or [0, 0]
        cuts = result.get("cut_samples", [0, 0])
        keep = not issue
        records.append(
            dict(
                number=idx,
                clip_id=k,
                stage=stage,
                decision="candidate" if keep else "hold",
                transcript_category_approved=k in approvals,
                accepted_checks=proofs.get(k, {}).get("accepted_checks", []),
                speaker_route="shared" if shared else "provisional" if keep else "hold",
                source_speaker_label=src["speaker"],
                speaker_id=POOL if shared else None,
                training_slot=SLOT if shared else None,
                identity_flags=identity_flags,
                shared_pool_approved=shared,
                voice_receipt=voice_receipt,
                speakers_detected=r.get("speakers_detected"),
                speech_s=r.get("speech_s"),
                overlap_s=r.get("overlap_s"),
                staged_section=meta["root"] + staged + ".enc" if staged else None,
                staged_generation=refs[staged]["generation"] if staged else None,
                staged_audio_sha256=result.get("audio_sha256") if pad else None,
                staged_code_sha256=result.get("code_sha256") if pad else None,
                staged_samples=result.get("samples") if pad else None,
                reference_cer=result.get("ref8_cer"),
                flags="|".join(issue),
                original_flags="|".join(r["flags"]),
                recheck_flags="|".join(revised["flags"]) if revised else "",
                source=src["source_id"],
                speaker=src["speaker"],
                style=src["style"],
                gender=src["gender"],
                seconds=src["duration"],
                output_samples=result.get("samples") if keep else None,
                prior_cer=r.get("cer"),
                recheck_cer=(revised or {}).get("recheck_cer"),
                lead_ms=result.get("lead_ms"),
                trail_ms=result.get("trail_ms"),
                added_start_ms=added[0],
                added_end_ms=added[1],
                trim_start_ms=cuts[0] / 24,
                trim_end_ms=cuts[1] / 24,
                speaker_purity=result.get("speaker_purity"),
                speaker_similarity=result.get("speaker_sim"),
                event_scores=result.get("event_scores"),
                edge_db=result.get("edge_db"),
                text=src["text"],
                marked=r.get("text_punct"),
                heard=(revised or {}).get("recheck_hypothesis")
                if revised
                else r.get("audit_text") or r.get("hypothesis"),
                audio="https://storage.googleapis.com/"
                + ref["bucket"]
                + "/"
                + quote(ref["name"])
                + "?generation="
                + str(ref["generation"]),
                section=path,
                generation=generation,
                source_sha256=r["source_sha256"],
                audio_sha256=result.get("audio_sha256") if keep else None,
                code_sha256=result.get("code_sha256") if keep else None,
                training_ready=False,
            )
        )
    eligible = [r for r in records if r["decision"] == "candidate"]
    held = [r for r in records if r["decision"] == "hold"]
    shared = [r for r in eligible if r["shared_pool_approved"]]
    named = [r for r in eligible if not r["shared_pool_approved"]]
    if len(named) != read(folder / "status.json")["encoded"] or len(eligible) + len(held) != 6570:
        raise ValueError("Coverage mismatch")
    sample = random.Random(314159).sample(named, min(len(named), 20))
    for r in records:
        r["audit"] = r in sample
    pairs, plan = listening_plan(named, job["merge_checks"])
    counts = dict(Counter(x for r in held for x in r["flags"].split("|")))
    summary = dict(
        total=len(records),
        screened=len(screened),
        candidates=len(eligible),
        shared_pool=len(shared),
        shared_seconds=sum(r["output_samples"] for r in shared) / 24000,
        provisional=len(named),
        padded_backups=sum(bool(r["staged_section"]) for r in records),
        padding_added=sum(bool(r["added_start_ms"] or r["added_end_ms"]) for r in records),
        staged_seconds=sum(r["staged_samples"] or 0 for r in records) / 24000,
        stage_sections=len({r["staged_section"] for r in records if r["staged_section"]}),
        review=len(held),
        candidate_seconds=sum(r["output_samples"] for r in eligible) / 24000,
        review_source_seconds=sum(r["seconds"] for r in held),
        recheck_held=sum(bool(r["flags"]) and k not in approvals for k, r in fix.items()),
        transcript_approved=len(approvals),
        transcript_passed=sum(r["transcript_category_approved"] for r in eligible),
        transcript_still_held=sum(r["transcript_category_approved"] for r in held),
        transcript_passed_seconds=sum(
            r["output_samples"] for r in eligible if r["transcript_category_approved"]
        )
        / 24000,
        completed_at=read(folder / "status.json")["stamp"],
        quality_held=sum(bool(r["flags"]) for r in screened.values()),
        sections_with_clips=len({r["section"] for r in eligible}),
        speaker_labels=len({r["speaker"] for r in eligible}),
        trimmed=sum(bool(r["trim_end_ms"] or r["trim_start_ms"]) for r in eligible),
        max_lead_ms=max((r["lead_ms"] for r in eligible), default=None),
        max_trail_ms=max((r["trail_ms"] for r in eligible), default=None),
        flags=counts,
        by_stage=dict(Counter(r["stage"] for r in held)),
        merge_checks=len(job["merge_checks"]),
        listening=plan,
        human_reviewed=0,
        training_ready=False,
        published=0,
        earlier_exclusions=24,
        held_out=679,
    )
    save(folder / "summary.json", summary)
    for file, rows in [
        ("all", records),
        ("review", held),
        ("candidates", eligible),
        ("shared-pool", shared),
        ("sample", sample),
        ("transcript-decisions", [r for r in records if r["transcript_category_approved"]]),
    ]:
        table(folder / (file + ".csv"), rows, list(records[0]))
    save(folder / "speaker-comparisons.json", job["merge_checks"])
    save(folder / "listening-plan.json", dict(plan, comparisons=pairs))
    ui = Path(__file__).with_name("combined_review.html").read_text()
    payload = (
        encode(dict(tag=folder.name, rows=records, summary=summary, pairs=pairs))
        .decode()
        .replace("<", "\\u003c")
    )
    (folder / "listen.html").write_text(ui.replace("__INPUT__", payload), encoding="utf8")
    return records, summary


def publish(folder, rows, summary):
    local_credentials()
    store = GCS()
    v = Vault(store, DEST, secret(KEY))
    root = "preparation/scraped-hi-candidates/" + folder.name + "/"
    proof = {}
    for kind, items in [
        ("candidates", [r for r in rows if not r["flags"]]),
        ("shared-pool", [r for r in rows if r["shared_pool_approved"]]),
        ("held", [r for r in rows if r["flags"]]),
        ("summary", summary),
    ]:
        ref = v.save(root + kind + "-" + sha(encode(items)) + ".json", items)
        if v.checked(ref) != encode(items):
            raise ValueError("Manifest drift")
        proof[kind] = ref
    save(folder / "cloud-index.json", proof)


def spool(folder, rows):
    # One immutable chunk per 200 rows for the existing Voice Lab bridge. No transcripts, keys or audio.
    stamp = read(folder / "status.json")["stamp"]
    snapshot = "e6-" + folder.name
    out = folder / "outbox"
    out.mkdir(exist_ok=True)
    for i in range(0, len(rows), 200):
        items = []
        for r in rows[i : i + 200]:
            fact = {
                k: r[k]
                for k in (
                    "clip_id",
                    "stage",
                    "decision",
                    "flags",
                    "original_flags",
                    "recheck_flags",
                    "transcript_category_approved",
                    "speaker_route",
                    "training_slot",
                    "identity_flags",
                    "shared_pool_approved",
                    "accepted_checks",
                    "staged_generation",
                    "staged_audio_sha256",
                    "staged_code_sha256",
                    "source_sha256",
                    "audio_sha256",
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
            fact.update(
                duration_ms=round(
                    r["staged_samples"] / 24
                    if r["staged_samples"]
                    else r["output_samples"] / 24
                    if r["output_samples"]
                    else 1000 * r["seconds"]
                ),
                sentence_sha256=sentence(r["text"]),
            )
            items.append(fact)
        ident = str(int(stamp * 1e9) + i) + "-" + sha(encode(items))[:32]
        event = dict(
            id=ident,
            snapshot=snapshot,
            run="e6-preparation",
            kind="e6_decisions",
            section=str(i // 200 + 1),
            step=i + len(items),
            time=stamp,
            metrics=dict(total=len(rows), items=items),
        )
        save(out / (ident + ".json"), event)
    return out


def sync(folder):
    from e5_prep.approved import TELEMETRY

    local_credentials()
    v = Vault(GCS(), TELEMETRY, secret(KEY))
    refs = []
    for path in sorted((folder / "outbox").glob("*.json")):
        e = read(path)
        refs.append(v.save("events/" + e["snapshot"] + "/" + e["run"] + "/" + e["id"], e))
    save(folder / "event-receipts.json", refs)


if __name__ == "__main__":
    os.umask(0o077)
    tag = sys.argv[1]
    if not re.fullmatch("[a-f0-9]{12}", tag):
        raise ValueError("Invalid run")
    loc = ROOT / "quality" / tag
    rows, summary = combine(loc)
    print(summary, flush=True)
    spool(loc, rows)
    if "--upload" in sys.argv:
        publish(loc, rows, summary)
        sync(loc)
        print("Verified indexes and encrypted event queue", flush=True)
