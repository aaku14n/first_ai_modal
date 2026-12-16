"""Augment the original random subset without re-sending any original 300 WAVs."""

import math
import random
from pathlib import Path

from .local import D, init, read, save, stage
from .originals import raw
from .store import digest


def panel():
    data = read(D / "source.json")
    rows = {r["clip_id"]: r for r in data["rows"] if r["split"] == "train"}
    old = read(D / "whisper-panel.json")
    assert len(old) == len(set(old)) == 300 and set(old) <= rows.keys()
    extra = random.Random(314160).sample(sorted(set(rows) - set(old)), math.ceil(len(rows) / 10) - len(old))
    assert len(extra) == 202 and not set(extra + old).intersection(data["test_ids"])
    save(D / "whisper-10pct.json", old + extra)
    yield D / "whisper-10pct.json", D / "whisper-10pct.json"
    for _, f in raw([rows[k] for k in extra]):
        yield D / "raw" / f.name, f


def asr():
    p = (
        Path.home()
        / ".cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
    )
    assert digest(p / "model.bin") == "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
    for name in ["model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json"]:
        yield Path("asr") / name, p / name


if __name__ == "__main__":
    bucket = init()
    stage(bucket, "input/audit-502", panel())
    stage(bucket, "input/asr", asr())
