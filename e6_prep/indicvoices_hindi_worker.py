"""Run on an A40 with mounted secrets. Store only encrypted, processed candidates and decisions."""

import argparse
import io
import json
import os
import tempfile
import zipfile
from collections import Counter
from itertools import islice
from pathlib import Path

from e5_prep.approved import DEST
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .cloud import diarize
from .delivery import blocks
from .fetch_indicvoices_hindi import SPEC, filename, records, require_a40
from .plan import CONFIG, read, sentence
from .prepare_indicvoices_hindi import metadata, prepare
from .rules import Hold


def profile():
    settings = read(CONFIG)
    settings.update(
        batch="indicvoices-hi",
        folder=SPEC["source"],
        section_size=SPEC["section_size"],
        stage_candidates=False,
        batch_id="indicvoices-hi-" + SPEC["revision"][:10],
    )
    return settings


def pack(row, audio, codes):
    import numpy as np

    if row["split"] != "train" or row["flags"] or row["transcript_status"] != "pass":
        raise ValueError("Unreviewed candidate")
    if sha(audio) != row["audio_sha256"] or codes.shape != ((row["samples"] + 1919) // 1920, 8):
        raise ValueError("Bad audio or code shape")
    if codes.dtype.kind not in "iu" or not 0 <= codes.min() <= codes.max() < 2048:
        raise ValueError("Bad code range")
    if sha(codes.astype("<i2").tobytes()) != row["code_sha256"]:
        raise ValueError("Bad code digest")
    tmp = io.BytesIO()
    np.save(tmp, codes, allow_pickle=False)
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as z:
        for name, body in (
            ("recording.flac", audio),
            ("mimi8.npy", tmp.getvalue()),
            ("transcript.json", encode(row)),
        ):
            z.writestr(zipfile.ZipInfo(name), body)
    return blob.getvalue()


def process_record(record, shard, index, deny, processor, vault, root):
    result = {"shard": shard, "row": index, "status": "hold"}
    try:
        row = metadata(record, shard, index, deny)
        result.update(
            clip_id=row["clip_id"],
            speaker=row["speaker"],
            style=row["style"],
            duration=row["duration"],
            text_hash=sentence(row["text_norm"]),
        )
        name = root + "/candidates/" + row["clip_id"] + ".zip"
        if vault.info(name):
            raw = vault.get(name)
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                restored = json.loads(z.read("transcript.json"))
                if (
                    restored["clip_id"] != row["clip_id"]
                    or restored["source_revision"] != SPEC["revision"]
                    or restored["text_raw"] != row["text_raw"]
                    or restored["speaker"] != row["speaker"]
                ):
                    raise ValueError("Candidate provenance drift")
                out = restored
        else:
            out, audio, codes = processor(record, row)
            result.update(cer=out.get("asr_agreement_cer"), native_rate=out.get("native_rate"))
            if out.get("flags") or audio is None or codes is None:
                return dict(result, reasons=sorted(set(out["flags"])) or ["unencoded"])
            if out["speakers_detected"] != 1 or out["overlap_s"] or not out["text_punct"]:
                raise Hold("speaker_or_text")
            raw = pack(out, audio, codes)
        receipt = vault.put(name, raw)
        return dict(
            result,
            status="awaiting_final_checks",
            reasons=[],
            candidate=receipt,
            cer=out["asr_agreement_cer"],
            native_rate=out["native_rate"],
            source_sha256=out["source_sha256"],
            audio_sha256=out["audio_sha256"],
            pcm_sha256=out["pcm_sha256"],
        )
    except Hold as exc:
        return dict(result, reasons=[str(exc)])


def run_sections(source, shard, process, vault, root, deny, cfg, seen, limit=None):
    counts = Counter()
    reasons = Counter()
    checkpoints = []
    n = cfg["section_size"]
    stream = iter(source)
    total = 0
    while limit is None or total < limit:
        length = min(n, limit - total) if limit is not None else n
        chunk = list(islice(stream, length))
        if not chunk:
            break
        key = f"{root}/sections/{shard:05d}-{total:07d}-{len(chunk):04d}"
        if vault.info(key):
            items = vault.read(key)
            if [(x["shard"], x["row"]) for x in items] != [(shard, total + i) for i in range(len(chunk))]:
                raise ValueError("Section drift")
            for item in items:
                if item.get("candidate"):
                    vault.checked(item["candidate"])
                    deny.add(item["text_hash"])
                    for k in seen:
                        seen[k].add(item[k])
        else:
            items = []
            for i, record in enumerate(chunk, total):
                item = process_record(record, shard, i, deny, process, vault, root)
                if item.get("candidate"):
                    deny.add(item["text_hash"])
                    for k in seen:
                        seen[k].add(item[k])
                items.append(item)
        checkpoints.append(vault.save(key, items))
        total += len(items)
        counts.update(r["status"] for r in items)
        reasons.update(f for r in items for f in r["reasons"])
        print(json.dumps(dict(shard=shard, processed=total, counts=dict(counts))), flush=True)
        if blocks(counts["hold"], total, cfg):
            break
    if not total:
        raise ValueError("No Hindi source rows")
    report = dict(
        processed=total,
        counts=dict(counts),
        reasons=dict(reasons),
        sections=checkpoints,
        stop_for_review=blocks(counts["hold"], total, cfg),
        published=0,
        source=SPEC["source"],
        revision=SPEC["revision"],
        attribution=SPEC["attribution"],
    )
    receipt = vault.save(f"{root}/reports/{shard:05d}-{total:07d}", report)
    print(json.dumps(dict(report_receipt=receipt)), flush=True)
    return report


def run(args):
    require_a40()
    if not args.release_id.isalnum() or len(args.release_id) > 40:
        raise ValueError("Unexpected release ID")
    from e4_cloud.speech import model

    from .engine import Engine

    cfg = profile()
    context = read(args.context)
    if (
        not context.get("blocked_sha256")
        or not context.get("prior_text_hashes")
        or not context.get("seen", {}).get("audio_sha256")
    ):
        raise ValueError("Missing protected inventory")
    import torch

    torch.set_grad_enabled(False)
    engine = Engine(args.assets, dict(context, profile=cfg), diarize(cfg), model())
    vault = Vault(GCS(), DEST, secret(args.key))
    deny = set(context["prior_text_hashes"])
    root = "preparation/indicvoices-hi/" + SPEC["revision"] + "/" + args.release_id
    identity = dict(config=cfg, spec=SPEC, context=sha(encode(context)), limit=args.limit)
    vault.save(root + "/identity", identity)
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        count = 0
        for record in records("valid", 0, temp):
            count += 1
            for field in ("normalized", "text", "verbatim"):
                if record.get(field):
                    deny.add(sentence(record[field]))
        if count != SPEC["valid_rows"]:
            raise ValueError("Incomplete protected validation list")

        def processor(r, row):
            return prepare(r, row, engine, Path(temp) / "clean.flac")

        remaining = args.limit
        for index in range(SPEC["train_shards"]):
            filename("train", index)
            data = records("train", index, temp)
            try:
                report = run_sections(data, index, processor, vault, root, deny, cfg, engine.seen, remaining)
            finally:
                data.close()
            if report["stop_for_review"]:
                print("Paused for review", report["reasons"], flush=True)
                return
            if remaining is not None:
                remaining -= report["processed"]
                if remaining == 0:
                    break


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, type=Path)
    parser.add_argument("--key", required=True, type=Path)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--scratch", type=Path, default=Path("/workspace"))
    parser.add_argument("--release-id", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--limit", type=int)
    group.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    run(args)
