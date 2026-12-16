"""Read pinned Hindi Parquet shards on the A40. No import-time network or model calls."""

import os
import tempfile
from pathlib import Path

from .plan import read

SPEC = read(Path(__file__).with_name("indicvoices.json"))
FIELDS = (
    "text",
    "lang",
    "duration",
    "samples",
    "speaker_id",
    "scenario",
    "task_name",
    "gender",
    "age_group",
    "verification_report",
    "verbatim",
    "normalized",
    "audio_filepath",
)


def require_a40():
    import torch

    if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
        raise RuntimeError("IndicVoices processing requires the cloud A40")


def filename(split, index):
    if split not in {"train", "valid"}:
        raise ValueError("Unexpected split")
    count = SPEC["train_shards"] if split == "train" else 1
    if type(index) is not int or not 0 <= index < count:
        raise ValueError("Invalid Hindi shard")
    return f"hindi/{split}-{index:05d}-of-{count:05d}.parquet"


def records(split, index, workdir):
    """One shard on ephemeral disk at a time. Validation yields text hashes' inputs only."""
    require_a40()
    from huggingface_hub import get_token, hf_hub_download

    token = get_token()
    if not token:
        raise RuntimeError("Mount an authorized read token on the cloud worker")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        path = hf_hub_download(
            repo_id=SPEC["repo"],
            repo_type="dataset",
            filename=filename(split, index),
            revision=SPEC["revision"],
            token=token,
            local_dir=tmp,
        )
        yield from parquet_rows(path, split)


def parquet_rows(path, split):
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as parquet:
        columns = ["text", "normalized", "verbatim"] if split == "valid" else list(FIELDS)
        fields = set(parquet.schema_arrow.names)
        if set(columns) - fields:
            raise ValueError("IndicVoices schema changed")
        if split == "train":
            columns += [name for name in ["style", "emotion", "recording_id", "source_id"] if name in fields]
        for batch in parquet.iter_batches(batch_size=8, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def native_eligible(info):
    """Apply the E6 input quality gate before gain or resampling."""
    return info.samplerate >= 24000 and info.channels == 1 and info.subtype == "PCM_16"
