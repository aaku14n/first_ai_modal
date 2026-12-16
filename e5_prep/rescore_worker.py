"""Read authenticated snapshots only. Never update a model or training state."""

import base64
import json
import time
import traceback
from pathlib import Path

import requests
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest
from flat_rasa.e4_whisper import OUT as LABELS

from .main_checks import download, send
from .main_training import DATA, assess


def check(probe, notify):
    assert torch.cuda.is_available() and "A40" in torch.cuda.get_device_name(0)
    cipher = AESGCM(base64.b64decode(probe.pop("training_key")))
    result_key = base64.b64decode(probe.pop("output_key"))
    normalized = DATA.parent / "normalized-main"
    assert digest(normalized / "source.json") == probe["source"]
    assert not DATA.exists()
    normalized.rename(DATA)
    assert digest(DATA / "source.json") == probe["source"]

    def read(k):
        return json.loads((DATA / k).read_bytes())

    keys = read("panel-ids.json")
    labels = [
        dict(clip_id=r["clip_id"], text=r["text"])
        for r in read("source.json")["rows"]
        if r["split"] == "validation" and r["clip_id"] in keys
    ]
    assert len(labels) == len(set(keys)) == 15
    ref = LABELS / "validation"
    ref.mkdir(exist_ok=True, parents=True)
    (ref / "panel-ids.json").write_text(json.dumps(keys))
    (ref / "e3-validation.json").write_text(json.dumps(labels))
    notify(stage="assets")
    download(probe["assets"], base64.b64decode(probe.pop("audio_key")))
    reports = {}
    for tag, job in probe["jobs"].items():
        try:
            notify(stage="loading", panel=tag, reports=reports)
            p = Path(job["file"])
            assert p.name == f"round-{job['round']:02d}.pt" and p == Path(p.name)
            for attempt in range(4):
                try:
                    r = requests.get(job["url"], timeout=(20, 240))
                    r.raise_for_status()
                    buf = r.content
                    p.write_bytes(cipher.decrypt(buf[:12], buf[12:], p.name.encode()))
                    assert digest(p) == job["sha256"]
                    del buf, r
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            folder = Path("speech") / tag
            notify(stage="scoring", panel=tag, reports=reports)
            assess(p, folder, panel_only=True)
            m = json.loads((folder / "manifest.json").read_bytes())
            assert m["keys"] == keys and m["checkpoint"] == job["sha256"] and m["round"] == job["round"]
            assert len(list(folder.glob("*.wav"))) == 75
            reports[tag] = send(
                probe, tag, [q for q in folder.iterdir() if q.suffix in {".json", ".csv", ".wav"}], result_key
            )
            notify(stage="verified", panel=tag, reports=reports)
            p.unlink()
            torch.cuda.empty_cache()
        except Exception as e:
            notify(
                stage="error",
                panel=tag,
                reports=reports,
                error=type(e).__name__,
                location=[
                    (Path(f.filename).name, f.lineno) for f in traceback.extract_tb(e.__traceback__)[-6:]
                ],
            )
            return
    notify(stage="complete", source=probe["source"], reports=reports)
