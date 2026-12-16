"""Approval boundary for a *finished* delivery, never for a pilot or intake."""

import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from e5_prep.approved import DEST
from e5_prep.storage import Vault, encode, sha

from .catalog import legacy, refresh
from .delivery import blocks
from .plan import CONFIG, OLD, RESERVED_SPEAKERS, read, sentence
from .rules import consent_for_clone, decisions, nfc
from .shared_pool import shared_delivery

REQUIRED = set(
    """clip_id audio audio_sha256 source_id start_s end_s duration_s sample_rate loudness_gain_db
    rms_db peak_db  text_raw text_source text_norm text_punct punct_source sentence_type
    events asr asr_agreement_cer transcript_status  g2p_version phonemes alignment pauses
    lead_ms trail_ms speaker_id speaker_purity speaker_sim overlap style emotion intensity
    label_source label_confidence snr_db pesq stoi si_sdr_db clipping reverb bandwidth_hz
    separated codes ref8_cer split flags""".split()
)


def check_readiness(rows, report, split, cfg):
    from .exclusions import excluded
    from .review_exclusions import check_saved

    if cfg.get("batch") == "scraped-hi":
        check_saved(rows, report)

    if not report.get("delivery_verified") or not split.get("frozen"):
        raise ValueError("Intake or unfrozen split")
    if (
        report["human_check"]["listened"] < 20
        or report["human_check"]["passed"] != report["human_check"]["listened"]
    ):
        raise ValueError("Complete listening checks and correct failures")
    if len(rows) != report["clips"] or not rows or report.get("pending") or report["unknown_phonemes"]:
        raise ValueError("Incomplete batch")
    if len({r["clip_id"] for r in rows}) != len(rows):
        raise ValueError("ID collision")
    if blocks(sum(r["split"] == "excluded" for r in rows), len(rows), cfg):
        raise ValueError("Loss exceeds 3%")
    seen = {}
    ids = set()
    for stage in ["train", "validation", "test", "clone_enroll", "clone_test", "excluded"]:
        a = {r["clip_id"] for r in rows if r["split"] == stage}
        if a != set(split.get(stage, [])) or a & ids:
            raise ValueError("Split mismatch")
        ids.update(a)
    if len(ids) != len(rows):
        raise ValueError("Unknown split")
    for r in rows:
        if r["split"] == "excluded":
            if not r.get("exclude_reason"):
                raise ValueError("Exclusion without reason")
            continue
        if excluded(r):
            raise ValueError("Recording excluded by speaker review")
        if seen.setdefault(r["source_id"], r["split"]) != r["split"]:
            raise ValueError("Source crosses splits")
        if REQUIRED - r.keys() or any(r[x] is None for x in REQUIRED - {"ref8_cer"}):
            raise ValueError("Missing required metadata")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", r["source_id"]) or r["clip_id"] != r[
            "source_id"
        ] + "_" + format(round(r["start_s"] * 1000), "08d"):
            raise ValueError("Invalid canonical ID")
        if r["speaker_id"] in RESERVED_SPEAKERS:
            raise ValueError("Speaker ID reserved for a collection awaiting source confirmation")
        if not re.fullmatch(r"spk_[0-9]{4}", r["speaker_id"]) and not (cfg.get("batch")=="scraped-hi" and shared_delivery(r)):
            raise ValueError("Unfrozen speaker")
        if r["split"].startswith("clone_") and not consent_for_clone(r["consent"]):
            raise ValueError("No cloning consent")
        if (
            r["text_source"] not in ["human", "human_corrected", "asr_agreed"]
            or r["transcript_status"] != "pass"
        ):
            raise ValueError("Unverified transcript")
        if r["text_source"] == "asr_agreed" and not 0 <= r["asr_agreement_cer"] <= 10:
            raise ValueError("Recognizer disagreement")
        if (
            r["peak_db"] > -1
            or r["sample_rate"] != 24000
            or r["codes"] != {"books": 8, "key": r["clip_id"], "store": "codes8.npz"}
        ):
            raise ValueError("Wrong codec reference or audio level")
        if not all(
            nfc(s) == s
            for s in [r["text_raw"], r["text_norm"], r["text_punct"], *[p for g in r["phonemes"] for p in g]]
        ):
            raise ValueError("Non-NFC")
        if sentence(r["text_norm"]) != sentence(r["text_punct"]):
            raise ValueError("Changed words")
        if any(decisions(r, cfg)):
            raise ValueError("Unresolved quality or speaker check")
    if not set(split["panel"]) <= set(split["validation"]):
        raise ValueError("Panel leakage")
    return sorted([r for r in rows if r["split"] == "train"], key=lambda r: r["clip_id"])


def batch_number(first, index):
    if first < 14 or index < 0:
        raise ValueError("Protected batch")
    return first + index // 1000


def publish_verified(folder, store, key, prior_index=None, *, context=None, key_path=None):
    # Run only on the cloud packaging host with a completed delivery and scoped storage access.
    import numpy as np
    import soundfile as sf

    folder = Path(folder)
    report, split = read(folder / "report.json"), read(folder / "splits.json")
    cfg = read(CONFIG)
    if context is None and cfg["batch"]=="scraped-hi":
        from .padding import padded_config
        cfg=padded_config(cfg,report)
    if context is not None:
        from .indicvoices_hindi_worker import profile
        from .catalog import NAME
        from e5_prep.storage import secret
        cfg = profile()
        if not prior_index or key_path is None or secret(key_path) != key:
            raise ValueError("Missing cloud publication inputs")
        catalog = Vault(store, DEST, key).read(NAME)
        if catalog.get("pending") or catalog["index_sha256"] != sha(encode(sorted(prior_index, key=lambda x: x["clip_id"]))):
            raise ValueError("Reconcile pending deliveries or changed inventory first")
    if folder.name != cfg["batch_id"]:
        raise ValueError("Wrong delivery")
    rows = [json.loads(line) for line in (folder / "clips.jsonl").read_text().splitlines()]
    accepted = check_readiness(rows, report, split, cfg)
    if not accepted:
        raise ValueError("Nothing approved")
    baseline = legacy() if prior_index is None else prior_index
    first = max(x["batch"] for x in baseline) + 1
    ids = {x["clip_id"] for x in baseline}
    if context is None:
        old = read(OLD / "source.json")["rows"] + read(OLD.parent / "reserved-local/source.json")
        texts = {sentence(x["text_original"]) for x in old}
        hashes = {x["audio_sha256"] for x in old}
    else:
        texts = set(context["prior_text_hashes"])
        hashes = set(context["seen"]["audio_sha256"])
        if not texts or not hashes:
            raise ValueError("Missing prior and held-out hashes")
    for r in rows:
        if r["split"] == "excluded":
            continue
        t = sentence(r["text_norm"])
        h = r["audio_sha256"]
        if not t or t in texts or h in hashes or r["clip_id"] in ids:
            raise ValueError("Duplicate or held-out match")
        texts.add(t)
        hashes.add(h)
    v = Vault(store, DEST, key)
    with np.load(folder / "codes8.npz", allow_pickle=False) as codes:

        def bundle(i, row):
            k = row["clip_id"]
            expected = "audio/" + row["source_id"] + "/" + k + ".flac"
            if row["audio"] != expected:
                raise ValueError("Unexpected path")
            raw = (folder / expected).read_bytes()
            info = sf.info(io.BytesIO(raw))
            if (
                info.format != "FLAC"
                or info.channels != 1
                or info.samplerate != 24000
                or info.subtype != "PCM_16"
                or sha(raw) != row["audio_sha256"]
                or abs(info.duration - row["duration_s"]) > 0.00005
            ):
                raise ValueError("File integrity")
            a = codes[k]
            if (
                a.shape != ((info.frames + 1919) // 1920, 8)
                or a.dtype.kind not in "iu"
                or not 0 <= a.min() <= a.max() < 2048
                or sha(a.astype("<i2").tobytes()) != row["code_sha256"]
            ):
                raise ValueError("Code integrity")
            b = io.BytesIO()
            np.save(b, a, allow_pickle=False)
            z = io.BytesIO()
            with zipfile.ZipFile(z, "w") as archive:
                for name, content in [
                    ("recording.flac", raw),
                    ("transcript.json", encode(row)),
                    ("mimi8.npy", b.getvalue()),
                ]:
                    archive.writestr(zipfile.ZipInfo(name), content)
            return batch_number(first, i), z.getvalue()

        # Verify the full input before the first upload; guard all existing numbered folders.
        for i, r in enumerate(accepted):
            bundle(i, r)

        def upload(pair):
            i, r = pair
            number, raw = bundle(i, r)
            path = f"training-ready/batch-{number:04d}/{r['clip_id']}.zip"
            obj = v.put(path, raw)
            return dict(
                clip_id=r["clip_id"],
                batch=number,
                location=DEST + "/" + path + ".enc",
                generation=obj["generation"],
                seconds=r["duration_s"],
                speaker=r["speaker_id"],
                style=r["style"],
                emotion=r["emotion"],
                gender=r["gender"],
                origin=r["origin"],
                sample_cer=r["asr_agreement_cer"],
                sample_wer=r.get("wer"),
                sha256=obj["sha256"],
            )

        with ThreadPoolExecutor(8) as pool:
            additions = list(pool.map(upload, enumerate(accepted)))
    delivery = folder.name if context is None else folder.name + "-" + sha(encode(additions))[:16]
    v.save("dataset-index/" + delivery + "/approved", additions)
    return refresh(store, baseline + additions, write=True, **({"key_path": key_path} if key_path else {}))
