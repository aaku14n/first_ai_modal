"""Fresh local training, one pass by default. Run with python -m clean_tts.train."""

import argparse
import csv
import json
import random
from datetime import datetime

import numpy as np
import torch

from .data import ROOT, SPLIT, collate, read_data, tokenize
from .model import SpeechModel, objective

BATCH = 2
SEED = 314159


def batches(clips):
    for i in range(0, len(clips), BATCH):
        yield clips[i : i + BATCH]


@torch.no_grad()
def evaluate(model, clips, device):
    # Loss at the recorded timing, and a separate text-only rollout with no target length.
    model.eval()
    book_losses = []
    matches = []
    frame_errors = []
    outputs = {}
    for group in batches(clips):
        batch = collate(group, device)
        _, by_book, _ = objective(model, batch)
        book_losses.extend([by_book.cpu()] * len(group))
        pred, samples, att = model.generate(batch[0])
        for i, c in enumerate(group):
            y = pred[i].cpu()
            y = y[y[:, 0] >= 0]
            n = min(len(y), len(c.codes))
            matches.append((y[:n] == c.codes[:n]).sum(0) / max(len(y), len(c.codes)))
            frame_errors.append(abs(len(c.codes) - len(y)))
            outputs[c.name] = y.numpy().astype(np.int16)
            outputs[c.name + "_durations"] = samples[i, : len(c.tokens)].cpu().numpy()
            outputs[c.name + "_attention"] = (
                att[i, :, : len(y), : len(c.tokens)].cpu().numpy().astype(np.float16)
            )
    ce = torch.stack(book_losses).mean(0)
    hits = torch.stack(matches).mean(0)
    stats = {
        "loss": ce.mean().item(),
        "text_match": hits.mean().item(),
        "frame_mae": float(np.mean(frame_errors)),
    }
    for i, (loss, match) in enumerate(zip(ce, hits, strict=True), 1):
        stats[f"book{i}_loss"] = loss.item()
        stats[f"book{i}_match"] = match.item()
    return stats, outputs


def fit(rounds, device, folder, report=None):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    splits, vocab, lex = read_data()
    prompts = json.loads((SPLIT / "unseen.json").read_text())
    if any(text in {c.text for clips in splits.values() for c in clips} for text in prompts):
        raise ValueError("New sentence duplicates a recorded sentence")
    prompt_ids = [tokenize([lex[w] for w in text.split()], vocab) for text in prompts]
    model = SpeechModel(len(vocab)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.98), weight_decay=0.01, foreach=False)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = {
        k: [dict(name=c.name, text=c.text, ids=c.tokens.tolist()) for c in v] for k, v in splits.items()
    }
    (folder / "data.json").write_text(
        json.dumps(
            dict(splits=manifest, unseen=prompts, vocab=vocab, lexicon=lex), ensure_ascii=False, indent=1
        )
    )
    if report:
        report.prepare(splits, vocab, model)
    best = float("inf")
    step = 0
    for epoch in range(1, rounds + 1):
        model.train()
        order = splits["train"].copy()
        random.Random(SEED + epoch).shuffle(order)
        costs = []
        for group in batches(order):
            opt.zero_grad(set_to_none=True)
            step += 1
            lr = 1e-4 * min(step / 40, 1)
            opt.param_groups[0]["lr"] = lr
            obj, _, timing = objective(model, collate(group, device))
            if report and step == 1:
                before = model.cross.in_proj_weight.detach().clone()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            costs.append((obj.item(), timing.item()))
            if report and (step == 1 or step % 10 == 0):
                if step == 1 and torch.equal(before, model.cross.in_proj_weight):
                    raise RuntimeError("Cross-attention did not update")
                report.batch(epoch, step, lr)
        log = dict(
            round=epoch,
            updates=step,
            lr=lr,
            objective=np.mean(costs, 0)[0],
            duration_loss=np.mean(costs, 0)[1],
        )
        outputs = {}
        # One CPU copy per evaluation avoids compiling variable shapes on Metal.
        if device == "mps":
            import copy

            probe = copy.deepcopy(model).cpu()
        else:
            probe = model
        for key, clips in splits.items():
            metrics, arrays = evaluate(probe, clips, "cpu")
            log.update({key + "_" + k: v for k, v in metrics.items()})
            outputs.update(arrays)
        for i, ids in enumerate(prompt_ids):
            codes, _, _ = probe.generate(ids[None])
            outputs[f"unseen_{i + 1}"] = codes[0].cpu().numpy().astype(np.int16)
        if not all(np.isfinite(v) for v in log.values()):
            raise ValueError("Non-finite metric")
        np.savez_compressed(folder / f"round-{epoch:03}.npz", **outputs)
        state = dict(
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            vocab=vocab,
            lexicon=lex,
            epoch=epoch,
            step=step,
            seed=SEED,
        )
        for name in ["latest"] + (["best-validation"] if log["validation_loss"] < best else []):
            tmp = folder / "saving.tmp"
            torch.save(state, tmp)
            tmp.replace(folder / (name + ".pt"))
        best = min(best, log["validation_loss"])
        with (folder / "metrics.csv").open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(log))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(log)
        if report:
            report.completed(log, outputs)
        print(" ".join(f"{k}={v:.5g}" for k, v in log.items() if "_book" not in k), flush=True)
    return model


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rounds", type=int, default=1)
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error("Set a positive number of rounds")
    output = ROOT / "artifacts" / "clean-tts" / datetime.now().strftime("%Y%m%d-%H%M%S")
    print(output, flush=True)
    fit(args.rounds, "mps" if torch.backends.mps.is_available() else "cpu", output)
