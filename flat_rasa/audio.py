"""Render text-only predictions on pause. No recorded codes enter generation."""

import base64
import json
from html import escape

import numpy as np
import soundfile as sf
import torch

from .prepare import BASE, OUT, ROOT


def listen(best, paused):
    from streaming_tts.codec import MimiCodec

    torch.set_num_threads(3)
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", device="cpu", codebooks=8)
    assert codec.identity["sha256"] == json.loads((BASE / "bundle/pilot.json").read_text())["codec"]["sha256"]
    clips = json.loads((OUT / "info.json").read_text())["clips"]
    paths = {r["clip_id"]: ROOT / r["audio"] for r in json.loads((BASE / "source.json").read_text())["rows"]}
    folder = OUT / "audio"
    folder.mkdir(exist_ok=True)

    def player(title, name, x):
        assert len(x) > 0 and np.isfinite(x).all()
        path = folder / (name + ".wav")
        sf.write(path, x, 24000, subtype="PCM_16")
        assert sf.info(path).frames == len(x)
        b64 = base64.b64encode(path.read_bytes()).decode()
        return (
            f"<div>{title} · {len(x) / 24000:.2f} s"
            f'<audio preload="none" controls src="data:audio/wav;base64,{b64}"></audio></div>'
        )

    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rasa listening comparison</title>
<style>
body{background:#eff4f8;color:#18344a;max-width:1160px;margin:3% auto;font:16px/1.5 system-ui;padding:0 18px}
section{background:white;border:1px solid #dce7ee;border-radius:14px;padding:18px;margin-bottom:15px}
article{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:15px}
audio{display:block;width:100%;margin-top:8px}h2{font-size:20px}
</style><h1>Rasa · Five training recordings</h1>
<p>Generated from phonemes alone. Best refers to the lowest validation code loss.
A limit marker means the model did not signal a stop before the 188-frame cutoff.</p>"""
    for c in clips:
        k = c["name"]
        page += f'<section>Clip {c["number"]}<h2 lang="hi">{escape(c["text"])}</h2><article>'
        x, sr = sf.read(paths[k])
        assert sr == 24000
        page += player("Original", k, x)
        for n in dict.fromkeys([best, paused]):
            with np.load(OUT / f"pred-{n}.npz") as z:
                y = z[k]
            assert y.shape[1] == 8 and 0 <= y.min() <= y.max() < 2048
            signal = np.concatenate(list(codec.decode_frames(iter(torch.tensor(y, dtype=torch.long)))))
            assert len(signal) == 1920 * len(y)
            capped = json.loads((OUT / f"map-{n}.json").read_text())["clips"][clips.index(c)]["capped"]
            title = "Best and paused" if best == paused else ("Best" if n == best else "Paused")
            page += player(f"{title} R{n}" + (" · limit" if capped else ""), f"{k}-r{n}", signal)
        page += "</article></section>"
    path = OUT / "listen.tmp"
    path.write_text(page + "</html>")
    path.replace(OUT / "listen.html")
    print("Saved listening comparison", best, paused, flush=True)


if __name__ == "__main__":
    last = json.loads((OUT / "status.json").read_text())["rounds"][-1]
    listen(last["best_round"], last["round"])
