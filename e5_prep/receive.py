"""Verify each encrypted A40 result against the pinned source, then mirror its membership."""

import io
import json
import os
import random
import time
import zipfile
from collections import Counter

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from clip_registry.export import sentence

from .approved import KEY, TELEMETRY, bundle, local_credentials
from .events import Reporter
from .gpu_stage import BASE, BUCKET, SNAP
from .pipeline import parts, rejection, remember, write_event
from .process import BASE as DATA
from .process import read
from .storage import GCS, Vault, encode, secret, sha


def atomic(path, data):
    tmp = path.with_suffix(".pending")
    tmp.write_bytes(data)
    tmp.replace(path)


def contents(name):
    data = (BASE / (name + ".enc")).read_bytes()
    payload = AESGCM(secret(BASE / "key")).decrypt(data[:12], data[12:], name.encode())
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        return {key: z.read(key) for key in ["audio", "codes8", "labels", "review", "speech"]}


def main():
    os.umask(0o077)
    local_credentials()
    store = GCS()
    v = Vault(store, TELEMETRY, secret(KEY))
    source = read(BASE / "data.json")
    rows = source["rows"]
    seen = {k: set(v) for k, v in source["seen"].items()}
    test = read(DATA / "reserved-test/source.json")["files"]
    seen["id"].update(test)
    seen["source"].update(r["source_sha256"] for r in test.values())
    job = read(BASE / "allocation.json")
    accepted = []
    held = []
    asr = []
    panel = set(random.Random(314159).sample(range(len(rows)), (len(rows) + 9) // 10))
    with Reporter(v, SNAP, "prepared") as events:
        events.emit("preparing", metrics=dict(total=len(rows)))
        for n, (key, s) in enumerate(parts(len(rows)), 1):
            name = f"section-{n:03d}"
            folder = f"snapshots/{SNAP}/{key}"
            block = rows[s]
            f = BASE / (name + ".enc")
            if not f.exists():
                write_event(v, folder, block)
                events.emit("picked", section=key, metrics=dict(clips=len(block)))
                while True:
                    try:
                        obj = store.info(BUCKET, job["root"] + name + ".enc")
                        if obj:
                            atomic(f, store.get(obj))
                            break
                    except Exception as exc:
                        print("Read retry", type(exc).__name__, flush=True)
                    if (BASE / "status.json").exists() and read(BASE / "status.json")["stage"] == "error":
                        raise RuntimeError("A40 reported failure")
                    time.sleep(8)
            content = contents(name)
            labels, review, speech = [json.loads(content[a]) for a in ["labels", "review", "speech"]]
            expected = {r["clip_id"]: r for r in block}
            if Counter(r["clip_id"] for r in labels + review) != Counter(expected.keys()):
                raise ValueError("ID mismatch")
            if not {r["clip_id"] for r in speech} <= {
                rows[i]["clip_id"] for i in panel if i in range(s.start, min(s.stop, len(rows)))
            }:
                raise ValueError("Unexpected speech ID")
            keep = []
            with (
                zipfile.ZipFile(io.BytesIO(content["audio"])) as aud,
                np.load(io.BytesIO(content["codes8"]), allow_pickle=False) as codes,
            ):
                ids = {r["clip_id"] for r in labels}
                if set(codes.files) != ids or set(aud.namelist()) != {k + ".flac" for k in ids}:
                    raise ValueError("Incomplete audio or code arrays")
                for r in labels:
                    k = r["clip_id"]
                    src = expected[k]
                    if (
                        any(
                            r[field] != src[field]
                            for field in ("text", "phonemes", "speaker", "style", "speaker_id")
                        )
                        or r["md5"] != src["ref"]["md5"]
                    ):
                        raise ValueError("Changed clip labels")
                    if r["phone_ids"] != [source["vocab"][p] for p in r["phonemes"]]:
                        raise ValueError("Invalid phoneme IDs")
                    reason = rejection(src, seen, source["vocab"])
                    if r["source_sha256"] in seen["source"] or r["pcm_sha256"] in seen["pcm"]:
                        reason = "held_or_duplicate_audio"
                    if reason:
                        review.append(dict(clip_id=k, reason=reason))
                        continue
                    body = bundle(r, aud.read(k + ".flac"), codes[k])
                    remember(seen, r)
                    keep.append(r)
                    accepted.append(
                        dict(
                            clip_id=k,
                            section=name,
                            sha256=sha(body),
                            samples=r["samples"],
                            text_hash=sentence(r["text"]),
                        )
                    )
            held.extend(review)
            asr.extend(speech)
            refs = {}
            for field, array in [("labels", keep), ("review", review), ("speech", speech)]:
                refs[field] = v.save(folder + "/" + field, array)
            metrics = dict(
                accepted=len(keep),
                review=len(review),
                processed=len(block),
                whisper=len(speech),
                flagged=sum(a["cer"] > 30 for a in speech),
            )
            v.save(
                folder + "/verified",
                dict(
                    objects=refs,
                    **metrics,
                    encrypted_section=job["root"] + name + ".enc",
                    ciphertext_sha256=sha(f.read_bytes()),
                ),
            )
            events.emit("verified", section=key, metrics=metrics)
            result = dict(
                sections=n,
                done=len(accepted) + len(held),
                passed=len(accepted),
                held=len(held),
                reasons=dict(Counter(r["reason"] for r in held)),
                whisper=len(asr),
                cer=float(np.mean([min(w["cer"], 100) for w in asr])) if asr else None,
                wer=float(np.mean([w["wer"] for w in asr])) if asr else None,
                flagged=sum(a["cer"] > 30 for a in asr),
            )
            atomic(BASE / "passed.json", encode(accepted))
            atomic(BASE / "review.json", encode(held))
            atomic(BASE / "whisper.json", encode(asr))
            atomic(BASE / "verified.json", encode(result))
            print("Verified", result["done"], result["passed"], result["held"], result["whisper"], flush=True)
        if result["done"] != 8291:
            raise ValueError("Incomplete source reconciliation")
        events.emit("sections_complete", metrics=result)


if __name__ == "__main__":
    main()
