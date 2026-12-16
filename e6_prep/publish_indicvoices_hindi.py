"""Publish processed candidates on the cloud host after the final E6 checks."""

import argparse
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

from e5_prep.approved import DEST
from e5_prep.storage import GCS, Vault, encode, secret, sha

from .fetch_indicvoices_hindi import SPEC, require_a40
from .indicvoices_hindi_worker import profile
from .plan import read
from .release import publish_verified

QUALITY = {
    "speaker_id",
    "speaker_purity",
    "speaker_sim",
    "speaker_confirmed",
    "music",
    "effects",
    "pesq",
    "stoi",
    "si_sdr_db",
    "reverb",
    "cut_word",
    "snr_db",
}


def load_batch(vault, root, review, folder):
    """Only a sealed review with matching receipts can authorize promotion."""
    import numpy as np

    if not review["frozen"] or review["revision"] != SPEC["revision"]:
        raise ValueError("Unfrozen review")
    report = review["report"]
    checks = review["decisions"]
    records = []
    covered = set()
    heard = set()
    speakers = {}
    with zipfile.ZipFile(folder / "codes8.npz", "w", allowZip64=True) as codes:
        for receipt in review["reports"]:
            if not receipt["name"].startswith(root + "/reports/"):
                raise ValueError("Foreign report")
            shard = json.loads(vault.checked(receipt))
            if shard["revision"] != SPEC["revision"] or shard["stop_for_review"]:
                raise ValueError("Source needs review")
            for ref in shard["sections"]:
                if not ref["name"].startswith(root + "/sections/"):
                    raise ValueError("Foreign section")
                for item in json.loads(vault.checked(ref)):
                    uid = f"{item['shard']}:{item['row']}"
                    if uid in covered:
                        raise ValueError("Repeated row")
                    covered.add(uid)
                    k = item.get(
                        "clip_id",
                        f"IVHI_{SPEC['revision'][:10]}_{item['shard']:05d}_{item['row']:07d}_00000000",
                    )
                    if item["status"] == "hold":
                        records.append(dict(clip_id=k, split="excluded", exclude_reason=item["reasons"][0]))
                        continue
                    if item["status"] != "awaiting_final_checks":
                        raise ValueError("Unknown preparation outcome")
                    decision = checks[k]
                    if decision.get("exclude_reason"):
                        records.append(
                            dict(clip_id=k, split="excluded", exclude_reason=decision["exclude_reason"])
                        )
                        continue
                    if item["candidate"]["name"] != root + "/candidates/" + k + ".zip":
                        raise ValueError("Foreign candidate")
                    with zipfile.ZipFile(io.BytesIO(vault.checked(item["candidate"]))) as bundle:
                        r = json.loads(bundle.read("transcript.json"))
                        if (
                            r["clip_id"] != k
                            or r["source_revision"] != SPEC["revision"]
                            or r["flags"]
                            or r["audio_sha256"] != decision["audio_sha256"]
                            or not decision.get("speaker_confirmed")
                            or decision.get("speaker_id") in {"spk_0001", "spk_0002"}
                            or r["speaker"] != decision["source_speaker"]
                        ):
                            raise ValueError("Candidate review mismatch")
                        if (
                            r["audio"] != "audio/" + r["source_id"] + "/" + k + ".flac"
                            or not k.startswith("IVHI_")
                            or "/" in k
                        ):
                            raise ValueError("Unexpected candidate path")
                        if (
                            speakers.setdefault(r["speaker"], decision["speaker_id"])
                            != decision["speaker_id"]
                        ):
                            raise ValueError("Inconsistent speaker mapping")
                        if r["source_id"] != k.removesuffix("_00000000") or r["kind"] != "indicvoices_hi":
                            raise ValueError("Candidate source ID mismatch")
                        r.update({field: decision[field] for field in QUALITY})
                        r.setdefault("ref8_cer", None)
                        r["training_ready"] = True
                        if decision.get("listening_passed") is True:
                            heard.add(k)
                        path = folder / r["audio"]
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(bundle.read("recording.flac"))
                        codes.writestr(k + ".npy", bundle.read("mimi8.npy"))
                        records.append(r)
    if len(heard) < 20 or len(heard) != report["human_check"]["passed"] or len(records) != report["clips"]:
        raise ValueError("Missing listening evidence or incomplete coverage")
    if not any(r["split"] == "train" for r in records):
        raise ValueError("Empty delivery")
    with np.load(folder / "codes8.npz", allow_pickle=False) as z:
        if set(z.files) != {r["clip_id"] for r in records if r["split"] == "train"}:
            raise ValueError("Code membership")
    (folder / "clips.jsonl").write_bytes(b"".join(encode(r) + b"\n" for r in records))
    (folder / "report.json").write_bytes(encode(report))
    (folder / "splits.json").write_bytes(encode(review["splits"]))


def main(args):
    require_a40()
    os.umask(0o077)
    store = GCS()
    context = read(args.context)
    review = read(args.review)
    rid = review["release_id"]
    if not rid.isalnum() or len(rid) > 40:
        raise ValueError("Invalid release")
    root = "preparation/indicvoices-hi/" + SPEC["revision"] + "/" + rid
    if secret(args.training_key) == secret(args.staging_key):
        raise ValueError("Use separate keys for staging and release")
    stage = Vault(store, DEST, secret(args.staging_key))
    if stage.read(root + "/identity")["context"] != sha(encode(context)):
        raise ValueError("Different source inventory")
    with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
        dest = Path(tmp) / profile()["batch_id"]
        dest.mkdir()
        load_batch(stage, root, review, dest)
        return publish_verified(
            dest,
            store,
            secret(args.training_key),
            context["prior_index"],
            context=context,
            key_path=args.training_key,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("review", "context", "staging-key", "training-key"):
        cli.add_argument("--" + flag, required=True, type=Path)
    cli.add_argument("--scratch", type=Path, default=Path("/workspace"))
    main(cli.parse_args())
