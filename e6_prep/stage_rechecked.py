"""Create-only encrypted candidate indexes. Media stays on cloud storage, pinned by version."""

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, encode, folder, secret, sha

from .launch_recheck import BASE, PREV, snapshot
from .plan import OLD, ROOT, read, save, sentence, table
from .recheck_report import report


def collect(loc=None):
    snapshot()
    meta = read(PREV / "finished.json")
    prior = read(PREV / "results.json")
    first = [r for r in prior if not r["flags"]]
    if len(first) != 2161:
        raise ValueError("Reconcile original counts")
    sources = {r["clip_id"]: r for r in read(ROOT / "job.after-review.json")["rows"]}
    held = read(ROOT / "held-out.json")
    blocked_sources = {r["source_id"] for r in held}
    old = read(OLD / "source.json")["rows"] + read(OLD.parent / "reserved-local/source.json")
    texts = {sentence(r["text_original"]) for r in old} | {sentence(r["text"]) for r in held}
    audio = {r["audio_sha256"] for r in old}
    names = {r["clip_id"] for r in old + held}
    originals = {r["source_sha256"] for r in old if r.get("source_sha256")}
    sections = {}
    keep = []
    flagged = []

    def include(parent, items):
        refs = read(parent / "receipts.json")["objects"]
        stamp = read(parent / "finished.json")
        for r in sorted(items, key=lambda x: x["clip_id"]):
            k = r["clip_id"]
            src = sources[k]
            supplied = sentence(src["text"])
            if (
                k in names
                or r["flags"]
                or src["split"] != "train"
                or not src["cleared"]
                or src["speaker"] != r["speaker"]
                or supplied != sentence(r["text_punct"])
            ):
                raise ValueError("Bad source membership")
            if parent == PREV:
                if (
                    not r["has_codes"]
                    or r["transcript_status"] != "pass"
                    or r["speakers_detected"] != 1
                    or r["overlap_s"]
                ):
                    raise ValueError("Unresolved original")
            h = hashes[k]
            reasons = []
            if src["source_id"] in blocked_sources:
                reasons.append("source_split")
            if supplied in texts:
                reasons.append("text_overlap")
            if r["audio_sha256"] in audio or h in originals:
                reasons.append("duplicate_audio")
            if src["checks"].get("max_pause_s", 0) > 1.2:
                reasons.append("long_pause")
            if reasons:
                flagged.append(dict(clip_id=k, reasons="|".join(reasons)))
                continue
            names.add(k)
            texts.add(supplied)
            audio.add(r["audio_sha256"])
            originals.add(h)
            part = f"part-{r['section']:03d}"
            path = stamp["root"] + part + ".enc"
            sections[path] = dict(refs[part], run=stamp["tag"], part=part)
            keep.append(
                dict(
                    clip_id=k,
                    section=path,
                    source_id=src["source_id"],
                    speaker_label=src["speaker"],
                    gender=src["gender"],
                    style=src["style"],
                    style_id=src["style_id"],
                    sentence_type="unknown",
                    samples=r["samples"],
                    audio_sha256=r["audio_sha256"],
                    code_sha256=r["code_sha256"],
                    source_sha256=h,
                    transcript=r["text_punct"],
                    **({"transcript_category_approval": accepted[k]} if k in accepted else {}),
                    training_ready=False,
                )
            )

    accepted = {}
    hashes = {r["clip_id"]: r["source_sha256"] for r in prior}
    include(PREV, first)
    if loc:
        report(loc)
        include(loc, [r for r in read(loc / "results.json")["rows"] if not r["flags"]])
        override = loc / "transcript-category.json"
        if override.is_file():
            dec = read(override)
            if dec["scope"] != "transcript_review_only" or dec["snapshot"] != sha(
                (loc / "results.json").read_bytes()
            ):
                raise ValueError("Invalid decision scope")
            allowed = {
                r["clip_id"]
                for r in read(loc / "results.json")["rows"]
                if r["flags"] == ["transcript_review"] and 10 < r["recheck_cer"] <= 25
            }
            if set(dec["clips"]) != allowed:
                raise ValueError("Approval drift")
            additions = []
            for r in prior:
                k = r["clip_id"]
                if k not in allowed:
                    continue
                if r["flags"] != ["transcript_review"] or dec["clips"][k] != sha(
                    encode([k, r["source_sha256"], r["text_punct"]])
                ):
                    raise ValueError("Approval data changed")
                accepted[k] = dec["clips"][k]
                additions.append(dict(r, flags=[], transcript_status="pass"))
            include(PREV, additions)
    if not keep:
        raise ValueError("No candidates")
    return dict(
        schema="e6-candidates-v1",
        training_ready=False,
        parent=meta["tag"],
        sections=sections,
        seconds=sum(r["samples"] for r in keep) / 24000,
        rows=keep,
    ), flagged


def stage(loc=None):
    os.umask(0o077)
    manifest, held = collect(loc)
    here = loc or PREV
    local_credentials()
    store = GCS()
    bucket, _ = folder(DEST)

    def verify(pair):
        name, ref = pair
        live = store.info(bucket, name)
        if not live or live["generation"] != ref["generation"] or live["size"] != ref["size"]:
            raise ValueError("Section no longer matches")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(verify, manifest["sections"].items()))
    vault = Vault(store, DEST, secret(KEY))
    root = "preparation/scraped-hi-candidates/" + here.name + "/"
    proof = vault.save(root + "index-" + sha(encode(manifest)) + ".json", manifest)
    if vault.checked(proof) != encode(manifest):
        raise ValueError("Index drift")
    rows = manifest["rows"]
    summary = dict(
        index=proof,
        sections=len(manifest["sections"]),
        seconds=manifest["seconds"],
        candidates=len(rows),
        speakers=len(set(r["speaker_label"] for r in rows)),
        held=len(held),
        reasons=dict(Counter(r["reasons"] for r in held)),
        published=0,
    )
    table(here / "stage-checks.csv", held, ["clip_id", "reasons"])
    table(here / "staged-candidates.csv", rows, list(rows[0]))
    save(here / "staging-receipt.json", summary)
    print(summary)


if __name__ == "__main__":
    import argparse
    import re

    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck")
    arg = parser.parse_args().recheck
    if arg and not re.fullmatch("[0-9a-f]{12}", arg):
        raise ValueError("Invalid run")
    stage(BASE / arg if arg else None)
