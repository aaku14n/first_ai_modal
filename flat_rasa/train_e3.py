"""Paired SYSPIN E3. By default validate a batch without starting training."""

import argparse
import copy
import hashlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import e3_data, e3_speech, tuned
from .depth_model import weighted_code_loss
from .e2b_data import WEIGHTS
from .experiment_zero import write_csv
from .model import SEED, WIDTH, batch
from .phone_guide import pack
from .syspin import OUT, ROOT, read, sha, write
from .train_depth import checkpoint
from .train_e2 import evaluate, probe

RUN = e3_speech.RUN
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
    post = grad[max(0, tuned.WARMUP - first_step + 1) :]
    return 20.0 if len(post) and float(np.mean(post > clip)) > 0.8 else clip


def config(split, batch_size=16):
    rounds = plan(len(split["train"]), batch_size)
    updates = sum(rounds)
    return dict(
        arm="e3",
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
        weights={"e3": WEIGHTS},
        codebooks=4,
        lr_schedule=dict(
            kind="cosine",
            total_updates=updates,
            warmup=tuned.WARMUP,
            peak=tuned.PEAK,
            final=tuned.rate(updates, updates),
        ),
        seed=SEED,
        limit=len(rounds),
        updates_per_round=rounds,
        temperature=0.8,
        top_k=50,
        selection="validation_book1",
        patience=PATIENCE,
        speech_keys=[r["clip_id"] for r in e3_speech.panel()],
        speech_rounds=[i for i in range(5, len(rounds) + 1, 5)],
        speech_sizes=e3_speech.SIZES,
        history_hiding=0,
        focus_sigma=2.0,
    )


def step_loss(model, items, keys, guides, device):
    x, y = batch(items, keys, device)
    logits, stop = model(x, y)
    code, books, eos = weighted_code_loss(logits, stop, y, logits.new_tensor(WEIGHTS))
    pos = model.alignment_loss(pack(guides, keys, device))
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


@torch.inference_mode()
def speech_codes(m, items, keys, n, folder):
    cpu = copy.deepcopy(m).cpu().eval()
    for mode in ["oracle", "free"]:
        result = {}
        for j in range(0, len(keys), 5):
            part = keys[j : j + 5]
            x, y = batch(items, part, "cpu")
            seq, _, _ = cpu.generate(
                x, real_first=y[:, :, 0] if mode == "oracle" else None, seed=SEED + (j + 1 if j < 15 else 1)
            )
            for k, a in zip(part, seq, strict=True):
                a = a[a[:, 0] >= 0]
                assert a.shape[1] == 4 and len(a)
                if mode == "oracle":
                    assert torch.equal(a[:, 0], items[k][1][:, 0])
                result[k] = a.numpy().astype("int16")
        np.savez_compressed(folder / f"{mode}20-{n}.npz", **result)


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


def preflight(model, items, names, guides, device="mps"):
    model.train()
    before = [p.detach().clone() for p in model.parameters()]
    loss, parts = step_loss(model, items, names, guides, device)
    assert torch.isfinite(parts).all()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tuned.CLIP, error_if_nonfinite=True)
    assert float(norm) > 0
    assert all(torch.equal(p, t) for p, t in zip(model.parameters(), before, strict=True))
    model.zero_grad(set_to_none=True)


def check_batch(items, names, guides, vocab):
    for size in (16, 8):
        try:
            probe_model = tuned.build(4, len(vocab)).to("mps")
            preflight(probe_model, items, names[-size:], guides)
            return size
        except RuntimeError as exc:
            if size == 8 or "out of memory" not in str(exc).lower():
                raise
            del probe_model
        torch.mps.empty_cache()


def main(train=False, gpu_check=False, trial=False):
    train = train or trial
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    items, split, vocab, counts, guides = e3_data.load()
    names = split["train"]
    size = check_batch(items, names, guides, vocab) if train or gpu_check else 16
    info = config(split, size)
    info["gpu_batch_verified"] = bool(train or gpu_check)
    updates = sum(info["updates_per_round"])
    clip = tuned.CLIP
    torch.manual_seed(SEED)
    model = tuned.build(4, len(vocab))
    if not train:
        model.eval()
        with torch.inference_mode():
            for keys in (names[:size], names[-size:]):
                loss, parts = step_loss(model, items, keys, guides, "cpu")
                assert torch.isfinite(parts).all() and len(parts) == 7
                assert torch.isfinite(loss)
            for name in ["validation"]:
                assert math.isfinite(evaluate(model, items, split[name])["validation_book1"])
        write(OUT / "e3-plan.json", info)
        print("Verified full dataset and E3 forward checks, no weight updates", flush=True)
        return
    assert torch.backends.mps.is_available()
    from streaming_tts.monitoring import Monitor
    from streaming_tts.run_naming import reserve_label

    run = OUT / "trial-batch16"
    if trial:
        run.mkdir(exist_ok=True)
        write(OUT / "e3-plan.json", info)
    else:
        run = RUN
        run.mkdir(exist_ok=False, parents=True)
    monitor = None if trial else Monitor(ROOT / "artifacts/live")
    identity = dict(
        experiment="syspin-e3",
        branch="syspin-e3",
        dataset_hash=sha(OUT / "source.json") + sha(OUT / "targets.npz"),
        architecture_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    label = (
        "E3 temporary GPU test"
        if trial
        else reserve_label(ROOT / "artifacts/monitor", identity) + " · E3 · SYSPIN"
    )
    preview = info["speech_keys"][-5:]
    probes = info["speech_keys"][:5]
    labels = read(OUT / "display.json")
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
    model = model.to("mps")
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tuned.rate(1, updates),
        betas=(0.9, 0.98),
        weight_decay=tuned.DECAY,
        foreach=False,
    )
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
        total = torch.zeros(7, device="mps")
        presented = 0
        norms = []
        for j, keys in enumerate(buckets(names, n, size), 1):
            assert not seen.intersection(keys)
            seen.update(keys)
            lr = tuned.rate(step + 1, updates)
            if trial and j == 1:
                tensors = [model.first[-1].weight, model.focus.step.weight, model.cross.in_proj_weight]
                tensors.extend(head.weight for head in model.depth.heads)
                before = [p.detach().clone() for p in tensors]
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            obj, parts = step_loss(model, items, keys, guides, "mps")
            obj.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
            opt.step()
            if trial:
                peak_memory = max(peak_memory, torch.mps.driver_allocated_memory())
                if j == 1:
                    assert all(not torch.equal(p, b) for p, b in zip(tensors, before, strict=True))
                    print("Verified GPU updates to all heads, position and cross-attention", flush=True)
            total += parts * len(keys)
            presented += len(keys)
            step += 1
            if j == 1 or j % 10 == 0 or j == limit:
                report(
                    f"E3 R{n} · batch {j}/{limit}",
                    f"{step} / {updates} updates",
                    dict(batch_size=len(keys), training_clips=len(names), lr=lr),
                )
        assert presented == len(names) and len(norms) == limit and seen == set(names)
        grad = torch.stack(norms).cpu().numpy()
        r = diagnostics(model, items, split, guides, total / presented, grad, clip)
        r["clip_norm"] = clip
        clip = adjust_clip(clip, grad, step - limit + 1)
        r["next_clip_norm"] = clip
        best, stale = progress(best, stale, r["validation_book1"])
        if not stale:
            best_round = n
        r.update(round=n, updates=step, lr=lr, best_round=best_round, rises=stale)
        trials.extend(probe(model, items, preview, probes, n, guides, r, folder=run))
        if not trial and n in info["speech_rounds"]:
            speech_codes(model, items, info["speech_keys"], n, run)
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
                "E3 temporary test finished", f"{step} updates, all {presented} training clips", {}, "paused"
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
                arm="e3",
                info=info,
                best=best,
                best_round=best_round,
                stale=stale,
                next_clip_norm=clip,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.mps.get_rng_state(),
            ),
            stale == 0,
        )
        records.append(r)
        write_csv(run / "metrics.csv", records)
        write_csv(run / "free-clips.csv", trials)
        done = stale >= PATIENCE or step == updates
        report(
            f"E3 R{n} · " + ("paused" if done else "complete"),
            f"Best R{best_round} · {stale} rounds without improvement",
            dict(
                round=n,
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
