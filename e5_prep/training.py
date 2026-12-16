"""Collect Voice Lab status and speech reports outside the trainer, including catch-up."""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

from .events import Reporter
from .storage import GCS, Vault, encode, secret, sha


def metrics(obj):
    # Strings containing transcripts, filenames or arbitrary status details stay local.
    if isinstance(obj, dict):
        return {
            k: metrics(v)
            for k, v in obj.items()
            if not isinstance(v, str)
            and k
            not in (
                "rows",
                "transcript",
                "reference",
                "prediction",
                "audio",
                "text",
                "phonemes",
                "paths",
                "codes",
            )
        }
    if isinstance(obj, list):
        return [metrics(v) for v in obj if not isinstance(v, str)]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (int, float, bool)) or obj is None:
        return obj
    return None


def collect(folder):
    state = json.loads((folder / "status.json").read_bytes())
    step = int(state["updates"])
    rows = state["rounds"]
    if step > 0:
        yield "training_started", 1, None, {}
    for row in rows:
        yield "round", int(row["updates"]), int(row["round"]), metrics(row)
    for file in sorted((folder / "speech").glob("*/scores.json")):
        label = file.parent.name
        if label != "best" and not label.isdigit():
            continue
        records = json.loads(file.read_bytes())
        n = int(label) if label != "best" else (rows[-1].get("best_round") if rows else None)
        if n is None:
            continue
        extra = {}
        for name in ("pauses", "questions", "performance"):
            side = file.with_name(name + ".json")
            if side.exists():
                extra[name] = json.loads(side.read_bytes())
        for score in records:
            mode = score["mode"]
            score.update(extra.get("pauses", {}).get(mode, {}).get("summary", {}))
            score.update(extra.get("performance", {}).get(mode, {}))
            if mode == "stream-full" and "questions" in extra:
                score["rising_questions"] = extra["questions"]["rising"]
            if not re.fullmatch("[a-zA-Z0-9_. -]{1,60}", score["mode"]):
                raise ValueError("Invalid speech mode")
            yield "speech", None, n, dict(metrics(score), mode=score["mode"], best_check=label == "best")
    phase = state["state"]
    current = metrics({k: v for k, v in state.items() if k not in ("rounds", "time")})
    yield (
        ("failed" if phase in ("error", "failed") else "paused" if phase == "paused" else "training"),
        step,
        None,
        current,
    )
    # Paused or interrupted workers must never assert every clip completed training.
    if phase in ("finished", "completed", "complete") and rows and rows[-1]["updates"] == step and step > 0:
        yield "training_complete", step, int(rows[-1]["round"]), current


class Collector:
    def __init__(self, report):
        self.report = report
        self.index = report.directory / "collected.ids"
        self.sent = set(self.index.read_text().splitlines()) if self.index.exists() else set()

    def poll(self, folder):
        count = 0
        for kind, step, epoch, payload in collect(folder):
            ident = sha(encode([self.report.snapshot, self.report.run, kind, step, epoch, payload]))
            if ident in self.sent:
                continue
            if self.report.emit(kind, step=step, epoch=epoch, metrics=payload, identity=ident[:32]):
                with self.index.open("a") as f:
                    f.write(ident + "\n")
                self.sent.add(ident)
                count += 1
        return count


def compatible(info, ready):
    mode = info.get("initialization")
    if mode != ready.get("initialization"):
        return False
    if mode == "fresh":
        return True
    from flat_rasa.e5_plan import PARENT

    return (
        mode == PARENT["initialization"]
        and info.get("parent_sha256") == ready.get("parent_sha256") == PARENT["sha256"]
        and ready.get("test_text_checked") is True
    )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--key-file", default=os.getenv("E5_KEY_FILE"))
    p.add_argument("--dest", default="gs://voice-emotion/GPU_POC/streaming-tts/e5")
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    v = Vault(GCS(), a.dest, secret(a.key_file))
    ready = v.read("snapshots/" + a.snapshot + "/ready")
    info = json.loads((a.folder / "info.json").read_bytes())
    if (
        info.get("snapshot") != a.snapshot
        or info.get("run") != a.run
        or not compatible(info, ready)
        or info.get("manifest_sha256") != ready["files"]["manifest.json"]["sha256"]
    ):
        raise ValueError("Training log and verified E5 snapshot must agree")
    with Reporter(v, a.snapshot, a.run) as report:
        c = Collector(report)
        while True:
            try:
                n = c.poll(a.folder)
                if n:
                    print("New metric events", n, flush=True)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if a.once:
                    raise
                print("Waiting for complete metrics", type(exc).__name__, flush=True)
            if a.once:
                break
            time.sleep(6)


if __name__ == "__main__":
    main()
