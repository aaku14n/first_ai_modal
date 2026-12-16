"""Immutable manifests, grouping and reference selection, without database writes."""

import hashlib
import json
import random
import threading
from collections import Counter, defaultdict
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path, *, require_reference=True) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    required = {
        "clip_id",
        "audio_uri",
        "audio_sha256",
        "text",
        "speaker_id",
        "source_group",
        "start_seconds",
        "end_seconds",
        "split",
        "reference_clip_id",
    }
    if not require_reference:
        required.remove("reference_clip_id")
    by_id = {}
    for row in rows:
        if not required <= row.keys() or not row["text"].strip():
            raise ValueError("Manifest missing required fields or text")
        if row["clip_id"] in by_id:
            raise ValueError("Duplicate clip identifier")
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError("Explicit split required")
        by_id[row["clip_id"]] = row
    groups = defaultdict(set)
    for row in rows:
        groups[row["source_group"]].add(row["split"])
        if not require_reference:
            continue
        ref = by_id.get(row["reference_clip_id"])
        if ref is None or ref["speaker_id"] != row["speaker_id"]:
            raise ValueError("Reference must exist and belong to the assigned speaker")
        if ref["clip_id"] == row["clip_id"] or ref["audio_sha256"] == row["audio_sha256"]:
            raise ValueError("Target cannot serve as its own reference")
        if ref["split"] != row["split"]:
            raise ValueError("Reference must remain within the target split")
        if ref["source_group"] == row["source_group"] and max(
            row["start_seconds"], ref["start_seconds"]
        ) < min(row["end_seconds"], ref["end_seconds"]):
            raise ValueError("Reference overlaps the target utterance")
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("Source group leakage across splits")
    if not any(r["split"] == "train" for r in rows):
        raise ValueError("No training clips")
    return rows


def prepare_rows(rows: list[dict], validation_groups: set[str], test_groups: set[str]) -> tuple[list, dict]:
    if not validation_groups or validation_groups & test_groups:
        raise ValueError("Provide disjoint validation/test groups; validation cannot be empty")
    available = {r["source_group"] for r in rows}
    if not (validation_groups | test_groups) <= available:
        raise ValueError("Requested held-out groups are not present")
    grouped = defaultdict(list)
    exclusions = Counter()
    seen_hashes = set()
    for original in sorted(rows, key=lambda r: (r["source_group"], r["start_seconds"], r["clip_id"])):
        row = dict(original)
        if row["audio_sha256"] in seen_hashes:
            exclusions["duplicate_audio_hash"] += 1
            continue
        seen_hashes.add(row["audio_sha256"])
        row["split"] = (
            "validation"
            if row["source_group"] in validation_groups
            else "test"
            if row["source_group"] in test_groups
            else "train"
        )
        grouped[(row["split"], row["speaker_id"])].append(row)
    result = []
    for candidates in grouped.values():
        for row in candidates:
            refs = [
                r
                for r in candidates
                if r["clip_id"] != row["clip_id"]
                and r["audio_sha256"] != row["audio_sha256"]
                and 2 <= r["end_seconds"] - r["start_seconds"] <= 10
                and (
                    r["source_group"] != row["source_group"]
                    or max(r["start_seconds"], row["start_seconds"])
                    >= min(r["end_seconds"], row["end_seconds"])
                )
            ]
            if not refs:
                exclusions["no_separate_reference_in_split"] += 1
                continue
            # Stable reference choice, preferring a short clear-length candidate.
            ref = min(refs, key=lambda r: (abs(r["end_seconds"] - r["start_seconds"] - 5), r["clip_id"]))
            row["reference_clip_id"] = ref["clip_id"]
            row["reference_candidates"] = sorted(r["clip_id"] for r in refs)
            result.append(row)
    retained = {r["clip_id"] for r in result}
    while any(r["reference_clip_id"] not in retained for r in result):
        result = [r for r in result if r["reference_clip_id"] in retained]
        retained = {r["clip_id"] for r in result}
    for row in result:
        row["reference_candidates"] = [c for c in row["reference_candidates"] if c in retained]
    report = {
        "rows": len(result),
        "splits": dict(Counter(r["split"] for r in result)),
        "excluded": dict(exclusions),
        "speaker_assignments": "preserved from studio",
        "reference_policy": "different non-overlapping utterance, same assigned speaker and split",
    }
    return result, report


def fetch_audio(row: dict, directory: Path, client=None) -> Path:
    destination = directory / (row["audio_sha256"] + ".wav")
    if destination.exists() and verified_digest(destination, row["audio_sha256"], receipt=destination.with_suffix(".verified.json")):
        return destination
    directory.mkdir(parents=True, exist_ok=True)
    uri = row["audio_uri"]
    temporary = destination.with_suffix(".partial")
    if uri.startswith("gs://"):
        from google.cloud import storage

        bucket, name = uri[5:].split("/", 1)
        (client or storage.Client()).bucket(bucket).blob(name).download_to_filename(
            str(temporary), timeout=60
        )
    else:
        import shutil

        shutil.copyfile(uri, temporary)
    if digest(temporary) != row["audio_sha256"]:
        temporary.unlink(missing_ok=True)
        raise ValueError("Audio checksum mismatch")
    temporary.replace(destination)
    verified_digest(destination, row["audio_sha256"], receipt=destination.with_suffix(".verified.json"))
    return destination


# Verified cache with optional local receipt. Metadata changes invalidate it.
# Receipts are a trusted-local optimization, NOT portable cryptographic attestation.
# Use force=True for an independent integrity audit or an untrusted cache directory.
_VERIFIED = {}
_VERIFY_LOCK = threading.Lock()

def verified_digest(path, expected, *, receipt=None, force=False):
    path = Path(path).resolve()
    st = path.stat()
    fingerprint = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    key = (str(path), expected)
    with _VERIFY_LOCK:
        if not force and _VERIFIED.get(key) == fingerprint: return True
        if receipt and not force:
            try:
                saved=json.loads(Path(receipt).read_text())
                if saved=={'path':str(path),'sha256':expected,'fingerprint':list(fingerprint)}:
                    _VERIFIED[key]=fingerprint
                    return True
            except (OSError,ValueError): pass
        if digest(path) != expected: return False
        after = path.stat()
        if fingerprint != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError('Audio changed during verification')
        _VERIFIED[key] = fingerprint
        if receipt:
            receipt=Path(receipt);tmp=receipt.with_suffix('.partial')
            tmp.write_text(json.dumps({'path':str(path),'sha256':expected,'fingerprint':fingerprint}));tmp.replace(receipt)
        return True


def select_reference(row, by_id, *, randomized=False, rng=None):
    """Training may vary references; validation/test always use the manifest choice."""
    if not randomized or row['split'] != 'train': return row['reference_clip_id']
    valid = []
    for candidate in row.get('reference_candidates', [row['reference_clip_id']]):
        ref = by_id.get(candidate)
        if not ref or ref['speaker_id'] != row['speaker_id'] or ref['split'] != row['split']: continue
        if ref['clip_id'] == row['clip_id'] or ref['audio_sha256'] == row['audio_sha256']: continue
        if ref['source_group'] == row['source_group'] and max(ref['start_seconds'], row['start_seconds']) < min(ref['end_seconds'], row['end_seconds']): continue
        valid.append(candidate)
    if not valid: raise ValueError('No valid separate reference for training')
    return (rng or random).choice(sorted(valid))
