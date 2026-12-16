"""Cloud-only media handling. The local controller builds a metadata-only, pinned input."""

from .edge_limit import POLICY

PAD_POLICY = dict(POLICY, min_ms=50, revision="scraped-hi-edges-v3")


def padded_config(original,report):
    from .edge_limit import final_config
    if report.get("edge_policy")!=PAD_POLICY:
        raise ValueError("Need the verified 50 ms delivery")
    cfg=final_config(original)
    for key in ("lead_ms","trail_ms"):
        cfg["quality"][key]=[50,60]
    cfg["edge_policy"]=PAD_POLICY.copy()
    return cfg


def add_ms(lead, trail):
    if any(x < 0 or x % 10 for x in (lead, trail)):
        raise ValueError("Unknown quiet time")
    return [max(0, 50 - x) for x in (lead, trail)]


def manifest(parent):
    from e5_prep.storage import encode, sha

    from .launch_recheck import PREV, quality_input
    from .plan import OLD, ROOT, read, sentence

    prior = quality_input(parent)
    original = read(PREV / "results.json")
    meta = read(PREV / "finished.json")
    proofs = read(PREV / "receipts.json")["objects"]
    index = {x["clip_id"]: x for x in prior["rows"]}
    raw = {x["clip_id"]: x for x in read(ROOT / "job.after-review.json")["rows"]}
    decision = read(parent / "padding-decision.json")
    if decision != dict(
        source=sha(encode(original)),
        recheck=sha((parent / "results.json").read_bytes()),
        policy=PAD_POLICY,
        accept_supplied_words_for_preparation=True,
        training_ready=False,
    ):
        raise ValueError("Missing or stale authorization for this intake")
    fixes = {x["clip_id"]: x for x in read(parent / "results.json")["rows"]}
    held = read(ROOT / "held-out.json")
    old = read(OLD / "source.json")["rows"] + read(OLD.parent / "reserved-local/source.json")
    texts = {sentence(x["text_original"]) for x in old} | {sentence(x["text"]) for x in held}
    blocked = {x["source_id"] for x in held}
    ids = {x["clip_id"] for x in old + held}
    shas = {x["audio_sha256"] for x in old} | {x.get("source_sha256") for x in old}
    rows = []
    sections = {}
    for r in sorted(original, key=lambda x: x["clip_id"] not in index):
        k = r["clip_id"]
        src = raw[k]
        if (
            k in ids
            or src["split"] != "train"
            or not src["cleared"]
            or not src["license_ref"]
            or src["speaker"] != r["speaker"]
        ):
            raise ValueError("Input membership changed")
        ids.add(k)
        re = fixes.get(k)
        flags = list((re or r)["flags"])
        approved = index.get(k, {}).get("transcript_category_approval")
        if approved:
            if flags != ["transcript_review"] or approved != sha(
                encode([k, r["source_sha256"], r["text_punct"]])
            ):
                raise ValueError("Transcript approval drift")
            flags = []
        # This approval is for edge padding only. Preserve independent flags.
        flags = [x for x in flags if x not in ("active_start", "active_end", "edge_review")]
        accepted_checks = []
        if r["has_codes"] and r["transcript_status"] != "reject" and (re or {}).get("recheck_cer", 0) <= 25:
            accepted_checks = sorted(set(flags) & {"transcript_review", "asr_recheck", "verify_edge_words"})
            flags = [f for f in flags if f not in accepted_checks]
        if not r["has_codes"]:
            flags.append("codes_missing")
        if r.get("speakers_detected") != 1 or r.get("overlap_s") != 0:
            if not set(flags) & {"speaker_change", "overlapping_speech", "codes_missing"}:
                flags.append("speaker_review")
        t = sentence(src["text"])
        if src["source_id"] in blocked:
            flags.append("source_split")
        if t in texts:
            flags.append("text_overlap")
        if r["source_sha256"] in shas or (r["audio_sha256"] and r["audio_sha256"] in shas):
            flags.append("duplicate_audio")
        if src["checks"].get("max_pause_s", 0) > 1.2:
            flags.append("long_pause")
        if not flags:
            if not t or t != sentence(r["text_punct"]):
                raise ValueError("Original words changed")
            if (
                r["transcript_status"] != "pass"
                and not approved
                and not accepted_checks
                and not (re and re["recheck_cer"] <= 10)
            ):
                raise ValueError("Unresolved text")
            texts.add(t)
            shas.update([r["source_sha256"], r["audio_sha256"]])
        part = f"part-{r['section']:03d}"
        path = meta["root"] + part + ".enc"
        sections[path] = dict(proofs[part], run=meta["tag"], part=part)
        rows.append(
            dict(
                clip_id=k,
                section=path,
                source_id=src["source_id"],
                speaker_label=src["speaker"],
                style_id=src["style_id"],
                transcript=r["text_punct"],
                source_sha256=r["source_sha256"],
                audio_sha256=r["audio_sha256"],
                code_sha256=r["code_sha256"],
                flags=sorted(set(flags)),
                accepted_checks=accepted_checks,
                transcript_category_approval=approved,
                recheck_cer=(re or {}).get("recheck_cer"),
                raw_ref=src["ref"] if not r["has_codes"] else None,
                training_ready=False,
            )
        )
    if len(rows) != 6570 or len(sections) != 66 or sum(bool(r["raw_ref"]) for r in rows) != 88:
        raise ValueError("Missing source sections")
    return dict(
        parent=meta["tag"],
        codec=prior["codec"],
        rows=rows,
        sections=sections,
        edge_policy=PAD_POLICY,
        quality=read(ROOT / "job.after-review.json")["profile"]["quality"],
        training_ready=False,
    )


def add_silence(row, pcm):
    import numpy as np

    from flat_rasa.syspin import quiet

    from .recheck_cloud import shift

    y = pcm.astype("float32") / 32768
    before = [quiet(y) * 10, quiet(y[::-1]) * 10]
    amounts = add_ms(*before)
    a, b = [n * 24 for n in amounts]
    result = np.pad(pcm, (a, b))
    if not np.array_equal(result[a : a + len(pcm)], pcm):
        raise ValueError("PCM mismatch")
    copy = dict(row, samples=len(result), added_ms=amounts, before_ms=before)
    if "ctc_ends_samples" in row and (a or b):
        ends, gaps = shift(row["ctc_ends_samples"], row["gaps"], a, b)
        copy.update(
            ctc_ends_samples=ends,
            gaps=gaps,
            pauses=[
                dict(p, start_s=p["start_s"] + a / 24000, end_s=p["end_s"] + a / 24000) for p in row["pauses"]
            ],
        )
    return copy, result


def restore_audio(row, raw, quality):
    import io

    import numpy as np
    import soundfile as sf

    from e5_prep.storage import sha
    from flat_rasa.e5_levels import normalize

    from .engine import read_clip

    if sha(raw) != row["source_sha256"]:
        raise ValueError("Raw recording drift")
    y, levels = normalize(read_clip(raw, dict(row, flags=[]), quality))
    pcm = np.rint(y.astype(float) * 32768).clip(-29204, 29204).astype("<i2")
    buf = io.BytesIO()
    sf.write(buf, pcm, 24000, format="FLAC", subtype="PCM_16")
    # Preview only. An unaligned clip cannot be used by the trainer.
    row.update(levels, samples=len(pcm), audio_sha256=sha(buf.getvalue()), code_sha256=None)
    for key in ("ctc_ends_samples", "gaps", "pauses"):
        row.pop(key, None)
    return buf.getvalue()
