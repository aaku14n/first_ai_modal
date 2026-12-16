"""Streaming SYSPIN E4. By default validate a batch without starting training."""

import argparse
import hashlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import e3_speech, e4_data, tuned
from .depth_model import weighted_code_loss
from .e4_device import DEVICE, clear, initialize, precision, rng_state
from .e4_device import peak_memory as driver_peak
from .e4_batch1 import B as OUT
from .e4_model import StreamingModel
from .e4_plan import SETTINGS
from .experiment_zero import write_csv
from .model import SEED, WIDTH, batch, code_loss, groups
from .phone_guide import pack
from .syspin import ROOT, read, sha, write
from .train_depth import checkpoint
from .train_e2 import probe

WEIGHTS = SETTINGS["model"]["weights"]
WARMUP = 500
RUN = e3_speech.RUN.parent / "e4"
ROUNDS = 40
POSITION = 0.1
PATIENCE = 5


def plan(size, batch_size=16):
    assert size > 0 and batch_size in (8, 16)
    return [math.ceil(size / batch_size)] * ROUNDS


def buckets(names, n, batch_size):
    batches = [names[i : i + batch_size] for i in range(0, len(names), batch_size)]
    random.Random(SEED + n).shuffle(batches)
    return batches


def adjust_clip(clip, grad, first_step):
    post = grad[max(0, WARMUP - first_step + 1) :]
    return 20.0 if len(post) and float(np.mean(post > clip)) > 0.8 else clip


def config(split, batch_size=16):
    rounds = plan(len(split["train"]), batch_size)
    updates = sum(rounds)
    return dict(
        arm="e4",
        dataset="SYSPIN Hindi female",
        training=len(split["train"]),
        final_full_round_batch_size=len(split["train"]) % batch_size or batch_size,
        validation=len(split["validation"]),
        test_reserved=20,
        audio_only_clips=0,
        batch=batch_size,
        width=WIDTH,
        position_weight=POSITION,
        clip_norm=tuned.CLIP,
        clip_after_warmup=dict(rate_threshold=0.8, raise_to=20),
        dropout=tuned.DROPOUT,
        weight_decay=tuned.DECAY,
        weights={"e4": WEIGHTS},
        codebooks=4,
        lr_schedule=dict(
            kind="cosine",
            total_updates=updates,
            warmup=WARMUP,
            peak=tuned.PEAK,
            final=rate(updates, updates),
        ),
        seed=SEED,
        limit=len(rounds),
        updates_per_round=rounds,
        temperature=0.6,
        top_k=20,
        selection="validation_book1 + mean(validation_books_2_3_4)",
        speaker_id=0,
        streaming=SETTINGS["model"],
        patience=PATIENCE,
        speech_keys=read(OUT / "panel-ids.json"),
        speech_rounds=[10, 20, 30, 40],
        speech_sizes=e3_speech.SIZES,
        history_hiding=0,
        focus_sigma=2.0,
    )


def step_loss(model, items, keys, guides, device):
    x, y = batch(items, keys, device)
    with precision(device):
        logits, stop = model(x, y)
    logits, stop = logits.float(), stop.float()
    code, books, eos = weighted_code_loss(logits, stop, y, logits.new_tensor(WEIGHTS))
    pos = model.alignment_loss(pack(guides, keys, device).float())
    loss = code + POSITION * pos
    return loss, torch.cat([books, eos[None], pos.detach()[None], loss.detach()[None]])


def progress(best, stale, loss):
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation loss")
    return (loss, 0) if loss < best else (best, stale + 1)


def averages(rows):
    return {
        k + "_mean5": float(np.mean([r[k] for r in rows[-5:]])) if len(rows) >= 5 else None
        for k in (
            "validation_book1",
            "train_book1",
            "focus_mae",
            "swap_gap",
            "train_minus_validation_book1",
            "grad_pre",
            "clip_pct",
        )
    }


def rate(step, total):
    if not 1 <= step <= total or total <= WARMUP:
        raise ValueError("Outside the fixed E4 schedule")
    if step <= WARMUP:
        return tuned.PEAK * step / WARMUP
    phase = (step - WARMUP) / (total - WARMUP)
    return tuned.PEAK * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))


@torch.inference_mode()
def evaluate(m, items, names):
    m.eval()
    device = next(m.parameters()).device
    books_count = items[names[0]][1].size(-1)
    totals = np.zeros(books_count + 1)
    swapped = blank = count = 0
    hits = np.zeros(4)
    for keys in groups(names):
        x, y = batch(items, keys, device)
        logits, stop = m(x, y)
        _, books, end = code_loss(logits, stop, y)
        totals += torch.cat([books, end[None]]).cpu().numpy() * len(keys)
        target = y[:, :, 0]
        live = target.ne(-100)
        hits += (logits.argmax(-1) == y).sum((0, 1)).cpu().numpy()
        count += int(live.sum())
        prev = tuned.history(y, books_count)

        def first_loss(memory, prev=prev, target=target, live=live):
            h, _ = m.decode(memory, None, prev)
            ce = F.cross_entropy(m.first(h).transpose(1, 2), target, reduction="none")
            return float((ce.sum(1) / live.sum(1)).sum())

        other = x.roll(1, 0)
        assert not (x == other).all(1).any()
        encoded, tokens, speaker = m.encode(other)
        swapped += first_loss((encoded, tokens, speaker))
        # One visible zero vector, no content, length or timing. Avoid all-masked NaNs.
        blank += first_loss((torch.zeros_like(encoded[:, :2]), torch.ones_like(tokens[:, :1]), speaker))
    totals /= len(names)
    first = totals[0]
    return dict(
        validation_loss=float(totals[:-1].mean()),
        validation_details=float(totals[1:4].mean()),
        validation_stop_loss=float(totals[-1]),
        **{f"accuracy_book{i + 1}_pct": float(100 * h / count) for i, h in enumerate(hits)},
        swap_gap=float(swapped / len(names) - first),
        blank_gap=float(blank / len(names) - first),
        **{f"validation_book{i}": float(v) for i, v in enumerate(totals[:-1], 1)},
    )


def diagnostics(m, items, split, guides, totals, grad, clip):
    r = evaluate(m, items, split["validation"])
    r.update(tuned.focus_errors(m, items, split["train"], guides, 4))
    tr = totals.cpu().tolist()
    r.update({f"train_book{i + 1}": v for i, v in enumerate(tr[:4])})
    r.update(
        train_loss=float(np.mean(tr[:4])),
        train_details=float(np.mean(tr[1:4])),
        train_minus_validation_book1=tr[0] - r["validation_book1"],
        position_loss=tr[5],
        position_share_pct=100 * POSITION * tr[5] / tr[6],
        optimization_loss=tr[6],
        grad_pre=float(np.median(grad)),
        grad_min=float(grad.min()),
        grad_max=float(grad.max()),
        grad_post=float(np.median(np.minimum(grad, clip))),
        clip_pct=float(100 * np.mean(grad > clip)),
    )
    return r


def preflight(model, items, names, guides, device=DEVICE):
    model.train()
    before = [p.detach().clone() for p in model.parameters()]
    loss, parts = step_loss(model, items, names, guides, device)
    assert torch.isfinite(parts).all()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tuned.CLIP, error_if_nonfinite=True)
    assert float(norm) > 0
    assert all(torch.equal(p, t) for p, t in zip(model.parameters(), before, strict=True))
    # This model is discarded. Verify the optimizer and mixed-precision update before the trial.
    torch.optim.AdamW(model.parameters(), lr=tuned.PEAK, weight_decay=tuned.DECAY).step()
    assert any(not torch.equal(p, t) for p, t in zip(model.parameters(), before, strict=True))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)


def check_batch(items, names, guides, vocab):
    probe_model = StreamingModel(len(vocab)).to(DEVICE)
    preflight(probe_model, items, names[-16:], guides)
    return 16


def main(train=False, gpu_check=False, trial=False, *, after_round=None):
    if train and not trial:
        trial_result = read(OUT / "trial-passed.json")
        assert (
            trial_result["source"] == sha(OUT / "source.json")
            and trial_result["codes"] == sha(OUT / "targets4.npz")
            and trial_result["gaps"] == sha(OUT / "gap-review/gaps.json")
            and trial_result["trainer"] == sha(Path(__file__))
            and trial_result["model"] == sha(Path(__file__).with_name("e4_model.py"))
        )
    train = train or trial
    torch.set_num_threads(3)
    initialize(SEED)
    items, split, vocab, counts, guides = e4_data.load()
    names = split["train"]
    cpu_items = items
    if DEVICE == "cuda" and (train or gpu_check):
        items = {k: (x.to(DEVICE), y.to(DEVICE)) for k, (x, y) in cpu_items.items()}

    size = check_batch(items, names, guides, vocab) if train or gpu_check else 16
    clear()
    if gpu_check and not train:
        assert DEVICE == "cuda" and size == 16
        write(
            OUT / "gpu-check.json",
            dict(device=torch.cuda.get_device_name(), batch=size, updates=1, peak_bytes=driver_peak()),
        )
        return
    info = config(split, size)
    info.update(
        device=DEVICE, bf16=DEVICE == "cuda", tf32=DEVICE == "cuda", codes_resident=DEVICE == "cuda" and train
    )
    info["gpu_batch_verified"] = bool(train or gpu_check)
    updates = sum(info["updates_per_round"])
    clip = tuned.CLIP
    initialize(SEED)
    model = StreamingModel(len(vocab))
    if not train:
        model.eval()
        with torch.inference_mode():
            for keys in (names[:size], names[-size:]):
                loss, parts = step_loss(model, items, keys, guides, "cpu")
                assert torch.isfinite(parts).all() and len(parts) == 7
                assert torch.isfinite(loss)
            for name in ["validation"]:
                assert math.isfinite(evaluate(model, items, split[name])["validation_book1"])
        write(OUT / "e4-plan.json", info)
        print("Verified full dataset and E4 forward checks, no weight updates", flush=True)
        return
    assert DEVICE in ("cuda", "mps")
    from streaming_tts.monitoring import Monitor
    from streaming_tts.run_naming import reserve_label

    run = OUT / "trial-batch16"
    if trial:
        run.mkdir(exist_ok=True)
        write(OUT / "e4-plan.json", info)
    else:
        run = RUN
        run.mkdir(exist_ok=False, parents=True)
    monitor = None if trial else Monitor(ROOT / "artifacts/live")
    identity = dict(
        experiment="syspin-e4",
        branch="syspin-e4",
        dataset_hash=sha(OUT / "source.json") + sha(OUT / "targets4.npz"),
        architecture_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    label = (
        "E4 temporary GPU test"
        if trial
        else reserve_label(ROOT / "artifacts/monitor", identity) + " · E4 · SYSPIN"
    )
    preview = info["speech_keys"][-5:]
    probes = info["speech_keys"][:5]
    labels = {r["clip_id"]: r["text"] for r in read(OUT / "source.json")["rows"]}
    tokens = {i: p for p, i in vocab.items()}
    clips = [
        dict(
            name=k,
            number=names.index(k) + 1,
            text=labels[k],
            labels=[tokens[t] for t in items[k][0].tolist()],
            seconds=counts[k] / 24000,
            expected=len(items[k][1]),
            overlaps=guides[k].tolist(),
        )
        for k in preview
    ]
    info.update(
        identity=identity,
        label=label,
        clips=clips,
        cap=188,
        guidance_unit="phone",
        guidance_weights=[0] * info["limit"],
        validation_rises=PATIENCE,
    )
    if trial:
        info.update(temporary=True, limit=1, speech_rounds=[])
    write(run / "info.json", info)
    write(run / "validation-preview.json", probes)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=rate(1, updates),
        betas=(0.9, 0.98),
        weight_decay=tuned.DECAY,
        foreach=False,
    )
    best_book1 = float("inf")
    best = float("inf")
    best_round = stale = step = 0
    records = []
    trials = []

    def report(phase, detail, metrics, state="running"):
        write(
            run / "status.json",
            dict(
                state=state,
                phase=phase,
                detail=detail,
                updates=step,
                limit=info["limit"],
                time=time.time(),
                rounds=records,
                rises=stale,
                lr=opt.param_groups[0]["lr"],
            ),
        )
        if trial:
            print(phase, detail, flush=True)
            return
        monitor.ingest(
            dict(
                identity=identity,
                label=label,
                step=step,
                state=state,
                metrics=metrics,
                status=dict(phase=phase, detail=detail),
            )
        )

    seen = set()
    peak_memory = 0
    for n, limit in enumerate(info["updates_per_round"][: info["limit"]], 1):
        seen.clear()
        start = time.monotonic()
        model.train()
        total = torch.zeros(7, device=DEVICE)
        presented = 0
        objectives = []
        norms = []
        for j, keys in enumerate(buckets(names, n, size), 1):
            assert not seen.intersection(keys)
            seen.update(keys)
            lr = rate(step + 1, updates)
            if trial and j == 1:
                tensors = [model.first[-1].weight, model.focus.step.weight, model.cross.in_proj_weight]
                tensors.extend(head.weight for head in model.depth.heads)
                before = [p.detach().clone() for p in tensors]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            obj, parts = step_loss(model, items, keys, guides, DEVICE)
            objectives.append(obj.detach())
            obj.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
            opt.step()
            if trial:
                peak_memory = max(peak_memory, driver_peak())
                if j == 1:
                    assert all(not torch.equal(p, b) for p, b in zip(tensors, before, strict=True))
                    print("Verified GPU updates to all heads, position and cross-attention", flush=True)
            total += parts * len(keys)
            presented += len(keys)
            step += 1
            if j == 1 or j % 10 == 0 or j == limit:
                report(
                    f"E4 R{n} · batch {j}/{limit}",
                    f"{step} / {updates} updates",
                    dict(batch_size=len(keys), training_clips=len(names), lr=lr),
                )
        assert presented == len(names) and len(norms) == limit and seen == set(names)
        grad = torch.stack(norms).cpu().numpy()
        r = diagnostics(model, items, split, guides, total / presented, grad, clip)
        r["clip_norm"] = clip
        clip = adjust_clip(clip, grad, step - limit + 1)
        r["next_clip_norm"] = clip
        r["selection_loss"] = r["validation_book1"] + r["validation_details"]
        best, stale = progress(best, stale, r["selection_loss"])
        if not stale:
            best_round = n
        r.update(round=n, updates=step, lr=lr, best_round=best_round, rises=stale)
        trials.extend(probe(model, cpu_items, preview, probes, n, guides, r, folder=run))
        r.update(averages([*records, r]))
        r["seconds"] = time.monotonic() - start
        if trial:
            r.update(
                sampled_peak_driver_mib=peak_memory / 2**20,
                training_clips=presented,
                validation_clips=len(split["validation"]),
                batch_size=size,
                full_batches=len(names) // size,
                remainder=len(names) % size,
                checkpoint_saved=False,
            )
            assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
            records.append(r)
            write_csv(run / "metrics.csv", records)
            write_csv(run / "free-clips.csv", trials)
            report(
                "E4 temporary test finished", f"{step} updates, all {presented} training clips", {}, "paused"
            )
            values = torch.stack(objectives).cpu().numpy()
            r.update(first10=float(values[:10].mean()), last10=float(values[-10:].mean()))
            if not r["last10"] < r["first10"]:
                raise ValueError("Trial loss did not fall")
            write(
                OUT / "trial-passed.json",
                dict(
                    source=sha(OUT / "source.json"),
                    codes=sha(OUT / "targets4.npz"),
                    gaps=sha(OUT / "gap-review/gaps.json"),
                    trainer=sha(Path(__file__)),
                    model=sha(Path(__file__).with_name("e4_model.py")),
                    metrics=r,
                ),
            )
            print(r, flush=True)
            return
        checkpoint(
            run,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=n,
                step=step,
                vocab=vocab,
                arm="e4",
                info=info,
                best=best,
                best_round=best_round,
                stale=stale,
                next_clip_norm=clip,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=rng_state(),
            ),
            stale == 0,
        )
        if r["validation_book1"] < best_book1:
            best_book1 = r["validation_book1"]
            (run / "best-book1.tmp").hardlink_to(run / "latest.pt")
            (run / "best-book1.tmp").replace(run / "best-book1.pt")
        if after_round is not None or n in info["speech_rounds"]:
            (run / f"round-{n}.pt").hardlink_to(run / "latest.pt")
        records.append(r)
        write_csv(run / "metrics.csv", records)
        write_csv(run / "free-clips.csv", trials)
        done = stale >= PATIENCE or step == updates
        report(
            f"E4 R{n} · " + ("paused" if done else "complete"),
            f"Best R{best_round} · {stale} rounds without improvement",
            dict(
                round=n,
                **{
                    k: r[k]
                    for k in r
                    if k.startswith(("accuracy_book", "validation_book"))
                    or k in ("selection_loss", "swap_gap", "focus_mae")
                },
                lr=lr,
                train_loss=r["train_book1"],
                val_a_loss=r["validation_book1"],
                grad_pre=r["grad_pre"],
                grad_post=r["grad_post"],
                clip_pct=r["clip_pct"],
                optimization_loss=r["optimization_loss"],
                early_stop_streak=stale,
            ),
            "paused" if done else "running",
        )
        if after_round is not None:
            after_round(n)
        if done:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true")
    mode.add_argument("--trial", action="store_true")
    parser.add_argument("--gpu-check", action="store_true")
    args = parser.parse_args()
    main(args.train, args.gpu_check, args.trial)
