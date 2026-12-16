"""Read SYSPIN label exports and bind all inputs to immutable GCS generations."""

import csv
import io
import json
import re
from collections import Counter
from pathlib import PurePosixPath

from clip_registry.export import sentence

from .storage import encode, sha

LABELS = {"metadata.csv", "transcripts.json"}


def reject_duplicate_keys(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Repeated key in transcript JSON")
        result[k] = v
    return result


def index(store, urls):
    refs = {}
    for url in urls:
        for ref in store.list(url):
            path = PurePosixPath(ref["name"])
            if set(p.lower() for p in path.parts) & {
                "test",
                "test_eval",
                "eval",
                "validation",
                "current-e4",
                "__macosx",
            }:
                continue
            if path.suffix.lower() != ".wav" and path.name not in LABELS:
                continue
            key = ref["bucket"], ref["name"]
            if refs.setdefault(key, ref) != ref:
                raise ValueError("Folder changed during scan")
    waves = {}
    meta = {}
    labels = {}
    duplicates = set()

    def add(group, k, value):
        if k in group and group[k] != value:
            duplicates.add(k)
        else:
            group[k] = value

    for _, r in sorted(refs.items()):
        path = PurePosixPath(r["name"])
        if path.suffix.lower() == ".wav":
            if not re.fullmatch("[A-Za-z0-9_-]{1,150}", path.stem):
                raise ValueError("Invalid clip ID")
            add(waves, path.stem, r)
            continue
        if r["size"] > 128 * 1024**2:
            raise ValueError("Label export too large")
        text = store.get(r).decode("utf-8-sig")
        if path.name == "metadata.csv":
            for line in csv.reader(io.StringIO(text), delimiter="|"):
                if not line:
                    continue
                if len(line) != 4:
                    raise ValueError("Expected filename, text, speaker and style separated by pipes")
                f, t, s, y = map(str.strip, line)
                if f.lower() in ("filename", "file", "audio") and s.lower() in ("speaker", "speaker_id"):
                    continue
                add(meta, PurePosixPath(f).stem, (t, s, y))
        else:
            for k, a in json.loads(text, object_pairs_hook=reject_duplicate_keys).items():
                add(labels, PurePosixPath(k).stem, a)
    issues = Counter()
    rows = []
    for k, r in sorted(waves.items()):
        t, s, y = meta.get(k, ("", "", ""))
        a = labels.get(k, {})
        if not isinstance(a, dict):
            raise ValueError("Invalid transcript entry")
        flags = []
        if k in duplicates:
            flags.append("ambiguous_id")
        if not t or not s or not y:
            flags.append("missing_metadata")
        if not a.get("transcript") or not isinstance(a.get("phonemes"), list) or not a.get("phonemes"):
            flags.append("missing_transcript_or_phones")
        if t and a.get("transcript") and sentence(t) != sentence(a["transcript"]):
            flags.append("text_mismatch")
        if a.get("phoneme_warning"):
            flags.append("phoneme_warning")
        ph = []
        for p in a.get("phonemes") or []:
            if not isinstance(p, str) and p is not None:
                raise ValueError("Invalid phone entry")
            phoneme = p or " "
            if phoneme == " " and (not ph or ph[-1] == " "):
                continue
            ph.append(phoneme)
        if ph and ph[-1] != " ":
            ph.append(" ")
        if not any(p != " " for p in ph):
            flags.append("empty_phones")
        issues.update(flags)
        rows.append(dict(clip_id=k, ref=r, text=t, speaker=s, style=y, phonemes=ph, flags=flags))
    summary = dict(
        wavs=len(rows),
        bytes=sum(r["size"] for r in waves.values()),
        metadata=len(meta),
        transcripts=len(labels),
        label_only=len((meta.keys() | labels.keys()) - waves.keys()),
        issues=dict(issues),
        speakers=len({r["speaker"] for r in rows if r["speaker"]}),
        styles=len({r["style"] for r in rows if r["style"]}),
        snapshot=sha(encode(list(refs[k] for k in sorted(refs))))[:20],
    )
    summary["complete"] = (
        bool(rows)
        and not summary["label_only"]
        and not any(issues[x] for x in ("missing_metadata", "missing_transcript_or_phones", "ambiguous_id"))
    )
    return rows, summary
