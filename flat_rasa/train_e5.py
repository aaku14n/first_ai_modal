"""E5 fresh start. Default command runs read-only CPU checks, with no training."""

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .depth_model import weighted_code_loss
from .e4_device import initialize, precision
from .e5_data import ROOT, Dataset, read
from .e5_model import StreamingModel
from .e5_plan import ARMS, BATCH, DATA, EVAL, MODEL, PER_ROUND, ROUNDS, TRAIN, learning_rate
from .model import BOS
from .train_e4 import averages, progress


def load_checkpoint(path):
    # Early base workers serialized the two best losses as NumPy float64.
    with torch.serialization.safe_globals([np.dtype, np._core.multiarray.scalar, type(np.dtype("float64"))]):
        return torch.load(path, map_location="cpu", weights_only=True)


def write(path, obj):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def loss(m, b):
    x, y, g, q = b
    with precision(y.device):
        logits, stop = m(x, y, sentence_type=q)
    code, books, eos = weighted_code_loss(
        logits.float(), stop.float(), y, logits.new_tensor(ARMS[m.arm]["weights"], dtype=torch.float32)
    )
    pos = m.alignment_loss(g.float())
    total = code + MODEL["position_weight"] * pos
    return total, torch.cat([books, eos.detach()[None], pos.detach()[None], total.detach()[None]])


@torch.inference_mode()
def evaluate(m, data):
    m.eval()
    total = np.zeros(m.books + 1)
    hits = np.zeros(m.books)
    focus = np.zeros(5)
    count = swapped = blank = 0
    names = data.names["validation"]
    for i in range(0, len(names), BATCH):
        keys = names[i : i + BATCH]
        x, y, g, q = data.batch(keys)
        logits, stop = m(x, y, sentence_type=q)
        _, books, end = weighted_code_loss(
            logits.float(), stop.float(), y, logits.new_tensor(ARMS[m.arm]["weights"])
        )
        total += torch.cat([books, end[None]]).cpu().numpy() * len(keys)
        hits += (logits.argmax(-1) == y).sum((0, 1)).cpu().numpy()
        live = y[:, :, 0].ne(-100)
        count += int(live.sum())
        dist = (m.center[:, :, None] - m.phoneme_pos[:, None]).abs()
        mark = g * ((x >= 81) & (x <= 84))[:, None]
        phone = g - mark
        focus += (
            torch.stack(
                [
                    phone.sum(),
                    (phone * dist).sum(),
                    mark.sum(),
                    (mark * dist).sum(),
                    (mark * (dist <= 0.5)).sum(),
                ]
            )
            .cpu()
            .numpy()
        )
        prev = F.pad(y[:, :-1].clamp_min(0), (0, 0, 1, 0), value=BOS)

        def score(memory, prev=prev, y=y, live=live):
            h, _ = m.decode(memory, None, prev)
            ce = F.cross_entropy(m.first(h).transpose(1, 2), y[:, :, 0], reduction="none")
            return float((ce.sum(1) / live.sum(1)).sum())

        swapped += score(m.encode(x.roll(1, 0), sentence_type=q.roll(1, 0)))
        h, t, v = m.encode(x, sentence_type=0)
        blank += score((torch.zeros_like(h[:, :2]), torch.ones_like(t[:, :1]), v))
    total /= len(names)
    a, b, c, d, e = focus
    r = dict(
        validation_loss=float(total[:-1].mean()),
        validation_details=float(total[1:-1].mean()),
        validation_stop_loss=float(total[-1]),
        swap_gap=swapped / len(names) - total[0],
        blank_gap=blank / len(names) - total[0],
        focus_mae=(b + d) / (a + c),
        focus_phone_mae=b / a,
        focus_mark_mae=d / c if c else None,
        aligned_mark_mass_within_half_position_pct=100 * e / c if c else None,
        **{f"validation_book{j + 1}": val for j, val in enumerate(total[:-1])},
        **{f"accuracy_book{j + 1}_pct": 100 * v / count for j, v in enumerate(hits)},
    )
    for kind, weights in (("punct", m.phones.weight[81:85]), ("sentence", m.sentence.weight)):
        for j, norm in enumerate(weights.norm(dim=1).tolist()):
            r[f"{kind}_norm_{j}"] = norm
    r["selection_loss"] = r["validation_book1"] + r["validation_details"]
    return r


def batches(names, epoch):
    out = [names[i : i + BATCH] for i in range(0, len(names), BATCH)]
    random.Random(DATA["seed"] + epoch).shuffle(out)
    if len(out) != PER_ROUND:
        raise ValueError("Unexpected schedule")
    return out


def save(folder, state, bests):
    path = folder / f"round-{state['epoch']:02d}.pt"
    tmp = folder / "checkpoint.partial"
    torch.save(state, tmp)
    tmp.replace(path)
    for name in ["latest.pt", *bests]:
        link = folder / (name + ".tmp")
        if link.exists():
            link.unlink()
        os.link(path, link)
        link.replace(folder / name)


def status(folder, records, step, phase, lr, **extra):
    write(
        folder / "status.json",
        dict(
            rounds=records,
            state=phase,
            updates=step,
            limit=TRAIN["max_updates"],
            lr=lr,
            time=time.time(),
            **extra,
        ),
    )
    if records:
        tmp = folder / "metrics.tmp"
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        tmp.replace(folder / "metrics.csv")


def run(args):
    os.umask(0o077)
    torch.set_num_threads(4)
    initialize(DATA["seed"])
    device = "cuda" if args.train else "cpu"
    if args.train and not torch.cuda.is_available():
        raise RuntimeError("CUDA training only")
    arm = args.arm
    spec = ARMS[arm]
    if args.train:
        from .e5_gate import configure

        configure(args.data)
        spec = ARMS[arm]
    data = Dataset(args.data, device, arm)
    model = StreamingModel(len(data.vocab), arm).to(device)
    if not args.train:
        model.eval()
        with torch.no_grad():
            total, _ = loss(model, data.batch(data.names["train"][-BATCH:]))
            if not torch.isfinite(total):
                raise ValueError("Nonfinite probe")
        print("CPU forward only", float(total), evaluate(model, data), flush=True)
        return
    from .e5_gate import enforce

    enforce(args.data, arm)
    if not data.audit["test_text_checked"]:
        raise ValueError("Reserved test sentence check required")
    if data.audit["long_internal_pct"] < 60:
        raise ValueError("Original punctuation coverage below 60 percent")
    folder = args.output / arm
    folder.mkdir(exist_ok=args.resume, parents=True)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate(1, arm), weight_decay=TRAIN["weight_decay"])
    source = data.audit["files"]["source.json"]
    config = dict(
        initialization="fresh",
        manifest_sha256=source,
        snapshot=source[:20],
        run=folder.name,
        arm=arm,
        training=dict(
            TRAIN,
            warmup=spec["warmup"],
            peak=spec["peak"],
            final=spec["final"],
            selection="validation_book1 + mean(all validation detail books)",
        ),
        model=dict(
            MODEL, layer_weights=spec["weights"], width=model.width, heads=model.heads, depth=spec["depth"]
        ),
        evaluation=EVAL | spec["goals"],
        data=dict(DATA, codebooks_trained=spec["books"]),
        speech_keys=read(args.data / "panel-ids.json"),
        coverage=data.audit["long_internal_pct"],
    )
    records = []
    best = best1 = math.inf
    stale = step = 0
    clip = TRAIN["clip_norm"]
    if args.resume:
        state = load_checkpoint(folder / "latest.pt")
        if state["info"] != config or state["vocab"] != data.vocab:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        records = state["records"]
        step = state["step"]
        best = state["best"]
        best1 = state["best1"]
        stale = state["stale"]
        clip = state["next_clip_norm"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        if stale >= TRAIN["patience"] or len(records) >= ROUNDS:
            raise ValueError("Already complete")
    write(folder / "info.json", config)
    for epoch in range(len(records) + 1, ROUNDS + 1):
        start = time.monotonic()
        model.train()
        total = torch.zeros(model.books + 3, device=device)
        norms = []
        post = []
        for keys in batches(data.names["train"], epoch):
            step += 1
            lr = learning_rate(step, arm)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            objective, metrics = loss(model, data.batch(keys, training=True))
            objective.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
            opt.step()
            norms.append(norm)
            if step > spec["warmup"]:
                post.append(norm)
            total += metrics * len(keys)
            if step % 10 == 0 or step == 1:
                try:
                    status(folder, records, step, "running", lr, epoch=epoch)
                except (OSError, ValueError, TypeError) as exc:
                    print("Monitor write failed", type(exc).__name__, flush=True)
        r = evaluate(model, data)
        tr = (total / len(data.names["train"])).tolist()
        r.update(
            round=epoch,
            updates=step,
            lr=lr,
            seconds=time.monotonic() - start,
            train_loss=float(np.mean(tr[:-3])),
            train_details=float(np.mean(tr[1:-3])),
            **{f"train_book{j + 1}": v for j, v in enumerate(tr[:-3])},
            train_minus_validation_book1=tr[0] - r["validation_book1"],
            position_loss=tr[-2],
            position_share_pct=100 * MODEL["position_weight"] * tr[-2] / tr[-1],
            optimization_loss=tr[-1],
            grad_pre=float(np.median(norms)),
            grad_min=min(norms),
            grad_max=max(norms),
            clip_norm=clip,
            grad_post=float(np.median(np.minimum(norms, clip))),
            clip_pct=float(np.mean(np.array(norms) > clip) * 100),
        )
        if post and np.mean(np.array(post) > clip) > TRAIN["clip_after_warmup_fraction"]:
            clip = TRAIN["raised_clip_norm"]
        labels = []
        if r["selection_loss"] < best:
            labels.append("best.pt")
        if r["validation_book1"] < best1:
            best1 = r["validation_book1"]
            labels.append("best-book1.pt")
        best, stale = progress(best, stale, r["selection_loss"])
        r.update(
            next_clip_norm=clip, rises=stale, best_round=epoch if not stale else records[-1]["best_round"]
        )
        r.update(averages(records + [r]))
        r = {k: float(v) if isinstance(v, np.generic) else v for k, v in r.items()}
        records.append(r)
        save(
            folder,
            dict(
                info=config,
                arm=arm,
                epoch=epoch,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                step=step,
                vocab=data.vocab,
                records=records,
                best=float(best),
                best1=float(best1),
                stale=stale,
                next_clip_norm=clip,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.cuda.get_rng_state(),
            ),
            labels,
        )
        stop = stale >= TRAIN["patience"] or epoch == ROUNDS
        if epoch <= 3 and (epoch > 1 and r["validation_book1"] >= records[-2]["validation_book1"]):
            print("Check early validation trend", flush=True)
        if epoch == 5 and r["accuracy_book1_pct"] < 16.7:
            print("First-code accuracy below E4", flush=True)
        if epoch == 10 and model.books == 8:
            for j in range(5, 9):
                metric = f"accuracy_book{j}_pct"
                if r[metric] <= records[4][metric]:
                    print("No improvement", metric, flush=True)
        try:
            status(folder, records, step, "completed" if stop else "running", lr)
        except (OSError, TypeError, ValueError) as exc:
            print("Checkpoint saved before monitor failure", type(exc).__name__, flush=True)
        if stop:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=tuple(ARMS), default="e5-base")
    p.add_argument("--train", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output", type=Path, default=Path("artifacts/clean-tts/wiki-depth/e5"))
    p.add_argument("--data", type=Path, default=ROOT)
    run(p.parse_args())
