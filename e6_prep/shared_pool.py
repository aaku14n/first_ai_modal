"""Restrict shared conditioning to independently verified single-voice recordings."""

from .rules import voice_check

IDENTITY = frozenset({"speaker_consistency", "different_voice_label", "single_example_identity"})
POOL = "spk_minor"
SLOT = 10


def qualifies(flags, first, segments, speaker_cfg):
    if (
        not flags
        or not set(flags) <= IDENTITY
        or not first.get("has_codes")
        or first.get("speakers_detected") != 1
        or first.get("overlap_s") != 0
        or not segments
    ):
        return False
    scan = voice_check(segments, first["seconds"], speaker_cfg)
    return scan["speakers_detected"] == 1 and scan["overlap_s"] == 0 and not scan["flags"]


def shared_delivery(row):
    # A reviewed label can be deliberately pooled without inventing an identity warning.
    explicit = (
        row.get("identity_flags") == []
        and row.get("training_slot") == SLOT
        and row.get("overlap_s") == 0
        and isinstance(row.get("pool_decision"), str)
        and len(row["pool_decision"]) == 64
        and all(c in "0123456789abcdef" for c in row["pool_decision"])
    )
    return (
        row.get("speaker_id") == POOL
        and row.get("origin") == "scraped-hi"
        and row.get("split") == "train"
        and row.get("speaker_route") == "shared"
        and bool(row.get("source_speaker_label"))
        and (explicit or bool(row.get("identity_flags")))
        and set(row["identity_flags"]) <= IDENTITY
        and row.get("speakers_detected") == 1
        and row.get("overlap_s") == 0
        and row.get("overlap") is False
        and row.get("speech_s", 0) >= 0.5
        and row.get("shared_pool_approved") is True
        and bool(row.get("voice_receipt"))
        and not row.get("flags")
    )
