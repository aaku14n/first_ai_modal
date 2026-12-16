"""Asynchronous, restart-safe telemetry spooled privately on the worker."""

import threading
import time
import uuid
from pathlib import Path

from .storage import encode


class Reporter:
    def __init__(self, vault, snapshot, run="prep", spool="artifacts/e5-outbox"):
        import re

        if any(not re.fullmatch("[a-zA-Z0-9_-]{1,80}", s) for s in (snapshot, run)):
            raise ValueError("Bad run or snapshot")
        self.vault = vault
        self.snapshot = snapshot
        self.run = run
        self.directory = Path(spool) / snapshot / run
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.consume, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(20)
        if any(self.directory.glob("*.json")):
            print("Pending event uploads retained for replay", flush=True)

    def emit(self, kind, *, section=None, step=None, epoch=None, metrics=None, identity=None):
        try:
            t = time.time_ns()
            name = f"{t}-{identity or uuid.uuid4().hex}"
            obj = dict(
                id=name,
                run=self.run,
                snapshot=self.snapshot,
                kind=kind,
                section=section,
                step=step,
                epoch=epoch,
                metrics=metrics or {},
                time=t / 1e9,
            )
            path = self.directory / (name + ".json")
            tmp = path.with_suffix(".pending")
            tmp.write_bytes(encode(obj))
            tmp.chmod(0o600)
            tmp.replace(path)
            return True
        except Exception as exc:
            print("Telemetry write failed", type(exc).__name__, flush=True)

    def ingest(self, payload):
        # Accept the same metric envelope as Voice Lab. Never export sample text or audio.
        m = payload.get("metrics", {})
        self.emit(
            "training" if "validation_loss" not in m else "round",
            step=payload.get("step"),
            epoch=m.get("round"),
            metrics=m,
        )

    def flush(self):
        for path in sorted(self.directory.glob("*.json")):
            self.vault.put("events/" + self.snapshot + "/" + self.run + "/" + path.stem, path.read_bytes())
            path.unlink()

    def consume(self):
        while True:
            final = self.stop.is_set()
            try:
                self.flush()
            except Exception as exc:
                print("Telemetry deferred", type(exc).__name__, flush=True)
            if final:
                return
            self.stop.wait(2)
