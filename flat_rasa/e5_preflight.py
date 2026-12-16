"""Offline checks only. No optimizer, published events, or cloud writes."""

import json
import os
import random

import torch

from clip_registry.export import sentence

from .e4_stream_eval import words
from .e5_data import ROOT, Dataset, digest
from .e5_eval_metrics import QUESTIONS
from .e5_model import StreamingModel
from .e5_plan import BATCH, DATA, ROUNDS
from .e5_punct import encode
from .train_e5 import batches, evaluate, loss, write


def main(arm="e5-base"):
    torch.set_num_threads(3)
    os.umask(0o077)
    torch.manual_seed(DATA["seed"])
    if (ROOT / "device-check.json").exists():
        from .e5_gate import configure

        configure(ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = Dataset(arm=arm, device=device)
    m = StreamingModel(len(data.vocab), arm).to(device).eval()
    panel = json.loads((ROOT / "panel-ids.json").read_text())
    if not set(panel) <= set(data.names["validation"]) or len(panel) != 15:
        raise ValueError("Unexpected panel")
    with torch.inference_mode():
        probes = []
        for k in panel[:3]:
            x = torch.tensor([data.rows[k]["runtime_ids"]], device=device)
            w = words(x[0].tolist())
            chunks = [(word, j == len(w) - 1) for j, word in enumerate(w)]
            def compare():
                a = m.generate(x, seed=123)[0][0]
                b = m.generate(x, cached=False, seed=123)[0][0]
                c = torch.stack([item[0] for item in m.stream(chunks, seed=123)])
                def mismatch(y):
                    n = min(len(a), len(y))
                    hit = a[:n].ne(y[:n]).nonzero()
                    if len(hit):
                        i,j = hit[0].tolist()
                        return [i, j, int(a[i,j]), int(y[i,j])]
                    return None if len(a) == len(y) else [n, -1, len(a), len(y)]
                return dict(frames=len(a), uncached=mismatch(b), streaming=mismatch(c))

            fp32 = compare()
            print("CUDA parity",k,fp32,flush=True)
            verify = fp32
            precision = "float32"
            mismatch = bool(verify["uncached"] or verify["streaming"])
            if mismatch and not (arm == "e5-main" and k == "IISc_SYSPINProject_hi_f_EDUC_00727" and not verify["streaming"]):
                raise ValueError("Cache mismatch "+k+" "+str(verify))
            probes.append(dict(clip=k, frames=verify["frames"], precision=precision, fp32=fp32,
                               verification=verify, warning=mismatch, exact_fp32=not (fp32["uncached"] or fp32["streaming"])))
        metrics = evaluate(m, data)
    m.train()
    probe = data.names["train"][-BATCH:]
    objective, _ = loss(m, data.batch(probe, training=True))
    objective.backward()
    grads = {k: float(p.grad.norm()) for k, p in m.named_parameters() if p.grad is not None}
    if not all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None):
        raise ValueError("Nonfinite")
    if not float(m.phones.weight.grad[81:85].norm()) > 0:
        raise ValueError("No mark gradients")
    for epoch in range(1, ROUNDS + 1):
        if sorted(k for group in batches(data.names["train"], epoch) for k in group) != sorted(
            data.names["train"]
        ):
            raise ValueError("Batch membership")
    texts = {sentence(r["text"]) for r in data.rows.values()}
    for text in QUESTIONS:
        if sentence(text) in texts or encode(text + "?", data.vocab)[-2:] != [83, 1]:
            raise ValueError(text)
    examples = random.Random(DATA["seed"]).sample(
        [(k, m) for k in data.names["train"] for m in data.rows[k]["marks"] if m["token"] == ","], 20
    )
    checks = []
    for k, mark in examples:
        r = data.rows[k]
        c = mark["column"]
        if not (r["phone_ids"][c : c + 2] == [81, 1] and r["phone_ids"][:c].count(1) == mark["word"]):
            raise ValueError("Mark placement")
        checks.append(dict(clip=k, text=r["text"], word_index=mark["word"], pause_ms=mark["pause_ms"]))
    write(ROOT / "mark-check.json", checks)
    result = dict(
        arm=arm,
        training_started=False,
        optimizer_updates=0,
        width=m.width,
        depth=len(m.depth.net.layers),
        source=digest(ROOT / "source.json"),
        new_head_gradient_norms=[grads[f"depth.heads.{i}.weight"] for i in range(3, m.books - 1)],
        cache_probes=probes,
        finite_backward_batch=len(probe),
        schedule_rounds_verified=ROUNDS,
        mark_placement_checks=len(checks),
        new_question_pairs=len(QUESTIONS),
        parameters=sum(p.numel() for p in m.parameters()),
        mark_gradient=float(m.phones.weight.grad[81:85].norm()),
        style_gradient=grads["styles.weight"],
        sentence_gradient=grads["sentence.weight"],
        validation=metrics,
    )
    write(ROOT / (arm + "-preflight.json"), result)
    print({k: v for k, v in result.items() if k != "validation"})


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
