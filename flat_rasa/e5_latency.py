"""Standalone device test. No training dataset or parent checkpoint required on the worker."""

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from streaming_tts.codec import MimiCodec

from .e5_data import ROOT, read
from .e5_gaps import guidance
from .e5_model import StreamingModel
from .e5_plan import DATA
from .e5_stream_eval import measure
from .train_e5 import loss


def prepare(root=ROOT):
    src = read(root / "source.json")
    rows = {r["clip_id"]: r for r in src["rows"]}
    panel = read(root / "panel-ids.json")
    assert len(set(panel)) == 15 and all(rows[k]["split"] == "validation" for k in panel)
    rng = random.Random(DATA["seed"])
    keys = rng.sample(
        sorted(k for k, r in rows.items() if r["split"] == "train" and 72000 <= r["samples"] <= 192000), 16
    )
    with np.load(root / "staged8.npz", allow_pickle=False) as store:
        return dict(
            source=read(root / "audit.json")["files"]["source.json"],
            vocab=len(src["vocab"]),
            panel=[
                dict(tokens=rows[k]["runtime_ids"], sentence=rows[k]["sentence_type"], frames=len(store[k]))
                for k in panel
            ],
            probe=[
                dict(
                    x=rows[k]["phone_ids"],
                    y=store[k].tolist(),
                    g=guidance(rows[k]).tolist(),
                    q=rows[k]["sentence_type"],
                )
                for k in keys
            ],
        )


@torch.inference_mode()
def trial(data, codec, width, depth, device):
    torch.manual_seed(DATA["seed"])
    m = StreamingModel(data["vocab"], books=8, width=width, depth=depth).to(device).eval()
    # A random EOS or focus cannot choose a representative duration. Stop at
    # recorded frame count without giving the model the reference audio.
    m.focus_stop = False
    m.stop[-1].weight.zero_()
    m.stop[-1].bias.fill_(-100.0)
    times = []
    results = []
    for i, r in enumerate([data["panel"][0]] + data["panel"]):
        if device == "cuda":
            torch.cuda.synchronize()
        _, _, metric = measure(
            m,
            codec,
            r["tokens"],
            0,
            DATA["seed"] + i,
            0,
            r["sentence"],
            frame_limit=r["frames"],
            timings=times if i else None,
        )
        if metric["frames"] != r["frames"] or metric["received_words"] != metric["total_words"]:
            raise ValueError("Partial timing run")
        if i:
            results.append(metric)
    p95 = float(np.percentile(times, 95))
    mean = float(np.mean(times))
    return dict(
        width=width,
        heads=m.heads,
        depth=depth,
        parameters=sum(p.numel() for p in m.parameters()),
        frames=len(times),
        mean_ms=mean,
        p95_ms=p95,
        first_ms=float(np.mean([r["first_ms"] for r in results])),
        rtf=mean / 80,
        passed=p95 <= 50 and mean <= 32,
        clips=results,
    )


def memorize(data, width, depth, device, notify):
    torch.manual_seed(DATA["seed"])
    m = StreamingModel(data["vocab"], books=8, width=width, depth=depth).to(device)
    for block in m.modules():
        if isinstance(block, nn.Dropout):
            block.p = 0.0
        if isinstance(block, nn.MultiheadAttention):
            block.dropout = 0.0
    m.first_temperature = 0
    x, y = [
        pad_sequence([torch.tensor(r[field]) for r in data["probe"]], batch_first=True, padding_value=pad).to(
            device
        )
        for field, pad in [("x", 0), ("y", -100)]
    ]
    g = torch.zeros(*y.shape[:2], x.shape[1], device=device)
    for i, r in enumerate(data["probe"]):
        g[i, : len(r["y"]), : len(r["x"])] = torch.tensor(r["g"], device=device)
    q = torch.tensor([r["q"] for r in data["probe"]], device=device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.05)
    for step in range(1, 801):
        m.train()
        opt.param_groups[0]["lr"] = 0.001 * min(step / 50, 1)
        opt.zero_grad(set_to_none=True)
        obj, metrics = loss(m, (x, y, g, q))
        obj.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 100, error_if_nonfinite=True)
        opt.step()
        if step % 25:
            continue
        losses = metrics[:8].tolist()
        result = dict(step=step, losses=losses, exact=None, passed=False)
        if max(losses) < 0.05 or step == 800:
            m.eval()
            pred, _, cap = m.generate(x, sentence_type=q)
            lengths = y[:, :, 0].ge(0).sum(1)
            exact = [
                not bool(cap[i]) and torch.equal(p[p[:, 0] >= 0], y[i, :n])
                for i, (p, n) in enumerate(zip(pred, lengths, strict=True))
            ]
            result.update(exact=sum(exact), passed=all(exact) and max(losses) < 0.05)
            result["lengths"] = pred[:, :, 0].ge(0).sum(1).tolist()
            result["reference_lengths"] = lengths.tolist()
            result["correct_prefix"] = sum(
                len(p) >= int(n) and torch.equal(p[:n], y[i, :n])
                for i, (p, n) in enumerate(zip(pred, lengths, strict=True))
            )
            result["failures"] = [i for i, ok in enumerate(exact) if not ok]
            result["last"] = (x.gt(1).sum(1) - 1).tolist()
            result["center_at_end"] = [
                float(m.center[i, min(int(n), m.center.shape[1]) - 1]) for i, n in enumerate(lengths)
            ]
            if step == 800 and not result["passed"]:
                m.focus_stop = False
                direct, _, dc = m.generate(x, sentence_type=q)
                result["ungated_diagnostic_only"] = sum(
                    not bool(dc[i]) and torch.equal(p[p[:, 0] >= 0], y[i, :n])
                    for i, (p, n) in enumerate(zip(direct, lengths, strict=True))
                )
                m.focus_stop = True
                from .e5_model import EndOfWordStop
                original = m.stop_policy
                m.stop_policy = EndOfWordStop
                alt, _, ac = m.generate(x, sentence_type=q)
                m.stop_policy = original
                result["spoken_end_diagnostic_only"] = sum(
                    not bool(ac[i]) and torch.equal(p[p[:, 0] >= 0], y[i, :n])
                    for i, (p, n) in enumerate(zip(alt, lengths, strict=True))
                )
            if result["passed"]:
                break
        notify(stage="memorization", progress=result)
    return result


def check(data, notify, receipt=Path("artifacts/mimi/receipt.json")):
    from .e4_device import initialize

    initialize(DATA["seed"])
    device = "cuda"
    result = dict(device=torch.cuda.get_device_name(0), source=data["source"], latency=[])
    codec = MimiCodec(receipt, device=device, codebooks=8)
    for width, depth in [(192, 4), (256, 4), (320, 4), (192, 3)]:
        if depth == 3 and any(r["passed"] for r in result["latency"]):
            break
        notify(stage="latency", width=width, depth=depth, **result)
        result["latency"].append(trial(data, codec, width, depth, device))
    candidates = [r for r in result["latency"] if r["passed"]]
    if candidates:
        r = max(candidates, key=lambda x: x["width"])
        result.update(width=r["width"], depth=r["depth"])
        del codec
        torch.cuda.empty_cache()

        def send(**kw):
            notify(**kw, summary=result)

        result["memorization"] = memorize(data, r["width"], r["depth"], device, send)
    notify(stage="complete", **result)
    return result
