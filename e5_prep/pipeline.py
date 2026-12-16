"""Resumable data-only E5 snapshots. Each section commits after authenticated read-back."""

import csv
import io
import json
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from clip_registry.export import sentence

from .catalog import index
from .storage import encode, sha

SECTION = 250
BATCH = 1000
VERSION = "syspin-e5-1"


def parts(n):
    for i in range(0, n, SECTION):
        yield f"batch-{i // BATCH + 1:04d}/section-{i % BATCH // SECTION + 1:02d}", slice(i, i + SECTION)


def media(entries):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z:
        for key, data in entries:
            # Fixed timestamps make retries identical even after a worker restart.
            z.writestr(zipfile.ZipInfo(key + ".flac"), data)
    return stream.getvalue()


def codes(arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def commit(v, name, rows, review, audio, targets):
    if len(rows) != len(targets) or len(rows) != len(audio):
        raise ValueError("Section outputs disagree")
    refs = {}
    for label, body in [
        ("audio", media(audio)),
        ("codes8", codes(targets)),
        ("labels", encode(rows)),
        ("review", encode(review)),
    ]:
        refs[label] = v.put(name + "/" + label, body)
    result = dict(objects=refs, accepted=len(rows), review=len(review), processed=len(rows) + len(review))
    v.save(name + "/verified", result)
    return result


def inspect(v, name, deep=False):
    receipt = v.read(name + "/verified")
    for obj in receipt["objects"].values():
        ref = v.info(obj["name"])
        if not ref or ref["generation"] != obj["generation"]:
            raise OSError("Replaced or missing output")
        if deep:
            v.checked(obj)
    return receipt


def section(v, name):
    receipt = inspect(v, name)
    return tuple(json.loads(v.checked(receipt["objects"][k])) for k in ("labels", "review"))


def test_hashes(path, source):
    if not path.is_file():
        return []
    if sha(path.read_bytes()) != source["metadata_sha256"]:
        raise ValueError("Wrong reserved-test metadata")
    records = {
        Path(k).stem: sentence(t)
        for k, t, _, _ in csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig")), delimiter="|")
    }
    return sorted(records[k] for k in source["files"])


def stage_base(v, test_metadata=None):
    from .process import BASE, MIMI, B, D, pcm_digest, previous, read, validate

    old, vocab, speakers, codec = previous()
    hold = read(BASE / "reserved-test/source.json")
    tests = test_hashes(Path(test_metadata) if test_metadata else Path(hold["folder"]) / "metadata.csv", hold)
    assets = {}
    for file in [MIMI, MIMI.parent / read(MIMI)["filename"], D / "aligner.pt"]:
        assets[file.name] = v.put("shared/assets/" + file.name, file.read_bytes())
    with np.load(B / "staged8.npz", allow_pickle=False) as archive:
        for key, s in parts(len(old)):
            name = "shared/e4/" + key
            if v.info(name + "/verified"):
                inspect(v, name)
                continue
            rows = []
            audio = []
            targets = {}
            for row, path in old[s]:
                k = row["clip_id"]
                data = path.read_bytes()
                if sha(data) != row["audio_sha256"]:
                    raise ValueError("E4 audio changed")
                y, sr = sf.read(io.BytesIO(data))
                if sr != 24000 or len(y) != row["samples"]:
                    raise ValueError("Wrong E4 audio format")
                row["pcm_sha256"] = pcm_digest(y)
                validate(row, archive[k])
                rows.append(row)
                targets[k] = archive[k]
                audio.append((k, data))
            commit(v, name, rows, [], audio, targets)
            print("Verified E4 section", key, len(rows), flush=True)
    source = read(D / "source.json")
    excluded = set(r["clip_id"] for r in source["rows"]) - {r["clip_id"] for r, _ in old}
    for file in [D / "review.csv", BASE / "five-hour-only.csv"]:
        with file.open(encoding="utf-8-sig") as f:
            excluded.update(
                r["clip_id"] for r in csv.DictReader(f) if r.get("reason") or r.get("review_flag")
            )
    conf = dict(
        version=VERSION,
        base_count=len(old),
        vocab=vocab,
        speakers=speakers,
        codec=codec,
        ctc_median=read(B / "timing-summary.json")["median"],
        assets=assets,
        held=sorted(excluded),
        test_ids=sorted(hold["files"]),
        test_source=sorted(r["source_sha256"] for r in hold["files"].values()),
    )
    v.save("shared/e4/base", conf)
    if tests:
        v.save("shared/e4/reserved-sentence-hashes", tests)
    return conf


def plan(v, urls):
    rows, report = index(v.store, urls)
    if not report["complete"]:
        raise ValueError("Missing, ambiguous or unmatched labels. Run inventory first.")
    base = v.read("shared/e4/base")
    if base["version"] != VERSION:
        raise ValueError("Use a new destination for a different preparation policy")
    speakers = dict(base["speakers"])
    for sp in sorted({r["speaker"] for r in rows} - speakers.keys()):
        speakers[sp] = len(speakers)
    if len(speakers) > 16:
        raise ValueError("More than 16 speakers")
    for row in rows:
        row["speaker_id"] = speakers[row["speaker"]]
    conf = dict(report=report, base=sha(encode(base)), version=VERSION, speakers=speakers, rows=rows)
    snapshot = sha(encode(conf))[:24]
    v.save("snapshots/" + snapshot + "/plan", conf)
    return snapshot


def remember(seen, r):
    for name, field in [
        ("id", "clip_id"),
        ("source", "source_sha256"),
        ("audio", "audio_sha256"),
        ("pcm", "pcm_sha256"),
    ]:
        seen[name].add(r[field])
    seen["text"].add(sentence(r["text"]))


def load_seen(v, base):
    seen = {k: set() for k in ("id", "text", "source", "audio", "pcm")}
    seen["id"].update(base["test_ids"] + base["held"])
    seen["source"].update(base["test_source"])
    if v.info("shared/e4/reserved-sentence-hashes"):
        seen["text"].update(v.read("shared/e4/reserved-sentence-hashes"))
    for key, _ in parts(base["base_count"]):
        rows, _ = section(v, "shared/e4/" + key)
        for r in rows:
            remember(seen, r)
    return seen


def rejection(r, seen, vocab):
    if r["flags"]:
        return ",".join(r["flags"])
    if r["clip_id"] in seen["id"]:
        return "reserved_or_seen_id"
    if not sentence(r["text"]) or sentence(r["text"]) in seen["text"]:
        return "reserved_or_repeated_text"
    if r["style"].lower() != "neutral":
        return "style_review"
    if set(r["phonemes"]) - vocab.keys():
        return "unknown_phones"
    if r["ref"]["size"] > 8 * 1024**2:
        return "oversize"
    return None


def write_event(v, name, rows):
    v.save(
        name + "/picked",
        [dict(clip_id=r["clip_id"], md5=r["ref"]["md5"], generation=r["ref"]["generation"]) for r in rows],
    )


def process_section(v, engine, items, seen, conf, downloads, report=None, key=None):
    from .process import Review

    rows = []
    review = []
    audio = []
    arrays = {}
    queue = {}

    def schedule(i):
        if i >= len(items):
            return
        r = items[i]
        if not rejection(r, seen, conf["vocab"]):
            queue[i] = downloads.submit(v.store.get, r["ref"])

    for i in range(8):
        schedule(i)
    for i, r in enumerate(items):
        k = r["clip_id"]
        why = rejection(r, seen, conf["vocab"])
        if not why:
            raw = queue.pop(i).result()
            try:
                with tempfile.TemporaryDirectory() as d:
                    out, a, flac = engine.process(r, raw, Path(d), seen)
                out["md5"] = r["ref"]["md5"]
                remember(seen, out)
                rows.append(out)
                arrays[k] = a
                audio.append((k, flac))
            except Review as err:
                why = str(err)
        elif i in queue:
            queue.pop(i).cancel()
        if why:
            review.append(dict(clip_id=k, reason=why, md5=r["ref"]["md5"]))
        if report and ((i + 1) % 25 == 0 or i + 1 == len(items)):
            report.emit(
                "progress",
                section=key,
                metrics={
                    "processed": i + 1,
                    "total": len(items),
                    "provisional_ok": len(rows),
                    "provisional_review": len(review),
                },
            )
        schedule(i + 8)
    return rows, review, audio, arrays


def batches(v, root, rows, only=None):
    result = []
    for i in range(0, len(rows), BATCH):
        if only is not None and only != i // BATCH + 1:
            continue
        prefix = f"{root}/batch-{i // BATCH + 1:04d}"
        names = [f"{prefix}/section-{j + 1:02d}" for j, _ in enumerate(parts(len(rows[i : i + BATCH])))]
        certs = [inspect(v, n) for n in names]
        done = sum(c["processed"] for c in certs)
        if done != len(rows[i : i + BATCH]):
            raise ValueError("Section count mismatch")
        obj = dict(processed=done, accepted=sum(c["accepted"] for c in certs), sections=names)
        v.save(prefix + "/complete", obj)
        result.append(obj)
    return result


def snapshot_plan(v, snapshot):
    root = "snapshots/" + snapshot
    conf = v.read(root + "/plan")
    base = v.read("shared/e4/base")
    if sha(encode(conf))[:24] != snapshot or conf["base"] != sha(encode(base)) or conf["version"] != VERSION:
        raise ValueError("Input snapshot changed")
    return root, conf, base


def run(v, snapshot, device="cuda", engine=None, report=None):
    root, conf, base = snapshot_plan(v, snapshot)
    seen = load_seen(v, base)

    def publish(name, key, output, end):
        receipt = commit(v, name, *output)
        if report:
            report.emit(
                "verified", section=key, metrics={k: receipt[k] for k in ("accepted", "review", "processed")}
            )
        if end % BATCH == 0 or end == len(conf["rows"]):
            number = (end - 1) // BATCH + 1
            summary = batches(v, root, conf["rows"], only=number)[0]
            if report:
                report.emit(
                    "batch_complete",
                    metrics={
                        "batch": number,
                        "processed": summary["processed"],
                        "accepted": summary["accepted"],
                    },
                )

    if report:
        report.emit("preparing", metrics={"total": len(conf["rows"])})
    with (
        tempfile.TemporaryDirectory() as d,
        ThreadPoolExecutor(8) as downloads,
        ThreadPoolExecutor(1) as uploads,
    ):
        prev = None
        for key, s in parts(len(conf["rows"])):
            name = root + "/" + key
            if v.info(name + "/verified"):
                rows, _ = section(v, name)
                for r in rows:
                    remember(seen, r)
                if report:
                    report.emit(
                        "verified",
                        section=key,
                        metrics={"accepted": len(rows), "review": len(_), "processed": len(rows) + len(_)},
                    )
                print("Reused", key, len(rows), flush=True)
                continue
            if engine is None:
                from .process import Processor, torch

                if device == "cuda" and not torch.cuda.is_available():
                    raise RuntimeError("GPU unavailable")
                for file, ref in base["assets"].items():
                    if Path(file).name != file:
                        raise ValueError("Invalid asset name")
                    (Path(d) / file).write_bytes(v.checked(ref))
                engine = Processor(device, Path(d), base)
            block = conf["rows"][s]
            write_event(v, name, block)
            if report:
                report.emit("picked", section=key, metrics={"clips": len(block)})
            print("Preparing", key, len(block), flush=True)
            output = process_section(v, engine, block, seen, base, downloads, report, key)
            if prev:
                prev.result()
            prev = uploads.submit(publish, name, key, output, s.start + len(block))
        if prev:
            prev.result()
    return batches(v, root, conf["rows"])


def status(v, snapshot):
    root, conf, base = snapshot_plan(v, snapshot)
    out = []
    for key, s in parts(len(conf["rows"])):
        name = root + "/" + key
        state = "pending"
        counts = {}
        if v.info(name + "/verified"):
            receipt = inspect(v, name)
            state = "verified"
            counts = {k: receipt[k] for k in ("accepted", "review")}
        elif v.info(name + "/picked"):
            state = "picked_unverified"
        out.append(dict(section=key, clips=len(conf["rows"][s]), state=state, **counts))
    return dict(
        snapshot=snapshot,
        sections=out,
        totals=dict(Counter(r["state"] for r in out)),
        test_sentence_check=bool(v.info("shared/e4/reserved-sentence-hashes")),
        ready=bool(v.info(root + "/ready")),
    )


def finalize(v, snapshot):
    """Build a compact training set from verified artifacts. No E4 weights."""
    from .process import validate

    root, conf, base = snapshot_plan(v, snapshot)
    if not v.info("shared/e4/reserved-sentence-hashes"):
        raise ValueError("Reserved test metadata needed to verify sentence isolation")
    protected = set(v.read("shared/e4/reserved-sentence-hashes"))
    if len(protected) < 1 or None in protected:
        raise ValueError("Invalid test hashes")
    batches(v, root, conf["rows"])
    manifest = []
    arrays = {}
    reviews = []
    splits = Counter()
    seen = dict(
        id=set(base["test_ids"]), text=protected, source=set(base["test_source"]), audio=set(), pcm=set()
    )
    for origin, n in [("shared/e4", base["base_count"]), (root, len(conf["rows"]))]:
        for key, _ in parts(n):
            name = origin + "/" + key
            rows, held = section(v, name)
            reviews.extend(held)
            cert = inspect(v, name)
            with np.load(io.BytesIO(v.checked(cert["objects"]["codes8"])), allow_pickle=False) as src:
                if set(src.files) != {r["clip_id"] for r in rows}:
                    raise ValueError("Code and transcript IDs differ")
                for r in rows:
                    k = r["clip_id"]
                    if (
                        k in seen["id"]
                        or sentence(r["text"]) in seen["text"]
                        or r["source_sha256"] in seen["source"]
                        or r["pcm_sha256"] in seen["pcm"]
                    ):
                        raise ValueError("Duplicate or held-out material")
                    if origin == root and r["split"] != "train":
                        raise ValueError("Unexpected extra split")
                    if r["speaker_id"] != conf["speakers"][r["speaker"]] or r["phone_ids"] != [
                        base["vocab"][p] for p in r["phonemes"]
                    ]:
                        raise ValueError("Vocabulary or speaker mismatch")
                    a = src[k]
                    validate(r, a)
                    remember(seen, r)
                    arrays[k] = a[:, :4].copy()
                    manifest.append(dict(r, section=name))
                    splits[r["split"]] += 1
    if splits["validation"] != 120 or splits["train"] <= 4535:
        raise ValueError("Expected preserved validation and new training data")
    files = {
        "targets4.npz": codes(arrays),
        "manifest.json": encode(
            dict(
                rows=manifest,
                speakers=conf["speakers"],
                vocab=base["vocab"],
                initialization="fresh",
                snapshot=snapshot,
            )
        ),
        "review.json": encode(reviews),
    }
    receipt = dict(
        initialization="fresh",
        split=dict(splits),
        review=len(reviews),
        train_seconds=sum(r["samples"] for r in manifest if r["split"] == "train") / 24000,
        speakers=dict(Counter(r["speaker"] for r in manifest if r["split"] == "train")),
        files={k: v.put(root + "/training/" + k, data) for k, data in files.items()},
    )
    v.save(root + "/ready", receipt)
    return receipt


def fetch(v, snapshot, dest):
    root, _, _ = snapshot_plan(v, snapshot)
    obj = v.read(root + "/ready")
    if obj["initialization"] != "fresh":
        raise ValueError("Unexpected initialization")
    target = Path(dest) / snapshot
    target.mkdir(exist_ok=True, parents=True)
    for name in ("manifest.json", "targets4.npz", "review.json"):
        p = target / name
        spec = obj["files"][name]
        if not p.exists() or sha(p.read_bytes()) != spec["sha256"]:
            tmp = p.with_suffix(".part")
            tmp.write_bytes(v.checked(spec))
            tmp.replace(p)
    (target / "ready.json").write_bytes(encode(obj))
    return obj["split"]
