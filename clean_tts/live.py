"""Publish completed rounds to a separate read-only heatmap and the existing local monitor."""

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from streaming_tts.monitoring import Monitor, TelemetryClient
from streaming_tts.run_naming import reserve_label

from .data import ROOT, SPLIT
from .train import SEED, fit

RUN = ROOT / "artifacts/clean-tts/hundred-live"
ROUNDS = 30


def save(p, value):
    temp = p.with_suffix(".part")
    temp.write_text(json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":")))
    temp.replace(p)


class Reporter:
    def __init__(self):
        self.step = 0
        self.records = []
        self.best = float("inf")
        self.rises = 0
        self.phase = "Starting"

    def prepare(self, splits, vocab, model):
        if [len(splits[k]) for k in ("train", "validation", "heldout")] != [100, 20, 10]:
            raise ValueError("Unexpected split")
        self.sel = sorted(random.Random(SEED).sample(range(100), 5))
        self.clips = [splits["train"][i] for i in self.sel]
        symbols = {v: k for k, v in vocab.items()} | {1: "gap"}
        manifest = []
        for i, c in zip(self.sel, self.clips, strict=True):
            labels = [symbols[t] for t in c.tokens.tolist()]
            words = c.text.split()
            assert labels.count("gap") == len(words) + 1
            manifest.append(
                dict(
                    number=i + 1,
                    text=c.text,
                    labels=labels,
                    expected=len(c.codes),
                    samples=c.samples.tolist(),
                    peaks=c.confidence.tolist(),
                )
            )
        self.identity = dict(
            experiment="clean-mimi-hundred",
            branch="sentence-two-stage",
            dataset_hash=hashlib.sha256((RUN / "data.json").read_bytes()).hexdigest(),
            architecture_hash=hashlib.sha256(
                b"".join(
                    Path(__file__).with_name(k).read_bytes() for k in ["model.py", "train.py", "data.py"]
                )
            ).hexdigest(),
        )
        self.label = (
            reserve_label(ROOT / "artifacts/monitor", self.identity)
            + " · Sentence encoder · 100 train · 20 validation · 10 held out"
        )
        self.mon = Monitor(ROOT / "artifacts/live")
        self.client = TelemetryClient(self.identity, self.mon.token)
        save(
            RUN / "info.json",
            dict(
                label=self.label,
                identity=self.identity,
                clips=manifest,
                limit=ROUNDS,
                params=sum(p.numel() for p in model.parameters()),
                source=str(SPLIT.relative_to(ROOT)),
            ),
        )
        print(self.label, "Random sample", [i + 1 for i in self.sel], flush=True)
        self.start = time.monotonic()

    def send(self, phase, detail, metrics, state="running"):
        status = dict(phase=phase, detail=detail)
        kwargs = dict(label=self.label, state=state, status=status)
        try:
            self.client.emit(self.step, metrics, **kwargs)
        except (OSError, ValueError):
            self.mon.ingest(dict(identity=self.identity, step=self.step, metrics=metrics, **kwargs))
        save(
            RUN / "status.json",
            dict(
                **status,
                state=state,
                updates=self.step,
                rounds=self.records,
                rises=self.rises,
                time=time.time(),
            ),
        )

    def batch(self, epoch, step, lr):
        self.step = step
        batch = (step - 1) % 50 + 1
        phase = f"R{epoch} · batch {batch}/50" if batch < 50 else f"R{epoch} · evaluating"
        self.send(
            phase,
            "Last complete curves stay visible until evaluation finishes.",
            dict(
                training_clips=100,
                unique_clips=min(100, step * 2),
                batch_size=2,
                lr=lr,
                presentations=step * 2,
            ),
        )
        if step == 1:
            print("First cross-attention update verified", flush=True)

    def completed(self, log, outputs):
        n = log["round"]
        rows = []
        for c in self.clips:
            a = outputs[c.name + "_attention"].astype("float32")
            y = outputs[c.name]
            ref = c.codes.numpy()
            d = outputs[c.name + "_durations"]
            assert a.shape == (4, len(y), len(c.tokens)) and np.isfinite(a).all()
            assert np.allclose(a.sum(-1), 1, atol=0.001)
            assert len(y) == (int(d.sum()) + 1919) // 1920
            hits = (y[: len(ref)] == ref[: len(y)]).sum(1)
            rows.append(
                dict(
                    attention=a.round(7).tolist(),
                    samples=d.tolist(),
                    frames=len(y),
                    match=float(hits.sum() / max(y.size, ref.size)),
                    hits=hits.tolist(),
                )
            )
        save(RUN / f"map-{n}.json", dict(round=n, clips=rows))
        v = log["validation_loss"]
        self.rises = self.rises + 1 if self.records and v > self.records[-1]["validation_loss"] else 0
        self.best = min(self.best, v)
        elapsed = time.monotonic() - self.start
        self.records.append({k: v for k, v in log.items() if "_book" not in k} | dict(seconds=elapsed))
        self.start = time.monotonic()
        phase = f"Round {n} complete" if n < ROUNDS else f"Round {n} · review point"
        detail = f"Best validation {self.best:.4f} · {self.rises} consecutive rises · alerts only"
        if self.rises >= 5:
            detail = "Validation warning · " + detail
        self.send(
            phase,
            detail,
            dict(
                round=n,
                train_loss=log["train_loss"],
                val_a_loss=v,
                val_b_loss=log["heldout_loss"],
                lr=log["lr"],
                optimization_loss=log["objective"],
                guidance_loss=log["duration_loss"],
                free_running_accuracy=log["train_text_match"],
                early_stop_streak=self.rises,
                round_seconds=elapsed,
                batch_size=2,
                training_clips=100,
                unique_clips=100,
                presentations=self.step * 2,
            ),
            state="paused" if n == ROUNDS else "running",
        )


if __name__ == "__main__":
    if not torch.backends.mps.is_available():
        raise RuntimeError("Mac GPU unavailable")
    report = Reporter()
    try:
        fit(ROUNDS, "mps", RUN, report)
    except BaseException as ex:
        if hasattr(report, "client"):
            report.send(
                "Training interrupted",
                type(ex).__name__,
                {},
                "paused" if isinstance(ex, KeyboardInterrupt) else "failed",
            )
        raise
