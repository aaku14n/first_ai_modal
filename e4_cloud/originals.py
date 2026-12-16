"""Archive eligible original WAVs once, outside the GPU's critical path."""

from pathlib import Path

from .local import LOCAL, D, init, read, save, stage
from .store import digest


def raw(entries):
    for r in entries:
        part = "extra_2h" if r.get("extra_2h") else "5h" if r.get("e3_only") else "10h"
        f = Path.home() / "Downloads" / ("syspin_hi_f_" + part) / "wavs" / (r["clip_id"] + ".wav")
        assert digest(f) == r["source_sha256"]
        yield Path("originals") / f.name, f


if __name__ == "__main__":
    bucket = init()
    source = read(D / "source.json")
    excluded = set(read(D / "whisper-panel.json"))
    rows = [
        r for r in source["rows"] if r["split"] in ("train", "validation") and r["clip_id"] not in excluded
    ]
    assert len(rows) == 4834 and not {r["clip_id"] for r in rows}.intersection(source["test_ids"])
    for i in range(0, len(rows), 500):
        name = f"input/original-{i // 500:02}"
        stage(bucket, name, raw(rows[i : i + 500]))
        save(LOCAL / "originals-progress.json", dict(archived=300 + min(i + 500, len(rows)), total=5134))
        # Only the newly created encrypted staging fragment, never any original audio.
        temp = LOCAL / (name.replace("/", "-") + ".enc")
        if temp.exists() and digest(temp) == read(temp.with_suffix(".json"))["sha256"]:
            temp.unlink()
