"""Local untimed Rasa experiment. Both monitor and heatmap consume completed round records."""

import copy
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from clean_tts.live import save
from streaming_tts.monitoring import Monitor, TelemetryClient
from streaming_tts.run_naming import reserve_label

from .model import BATCH, CAP, SEED, Model, batch, data, groups, loss
from .prepare import OUT, ROOT, digest

from . import word_guide, phone_guide
from .settings import WORD_GUIDE, PHONE_GUIDE, GUIDED, WIKI_ONLY, LR_DECAY
guide = phone_guide if PHONE_GUIDE else word_guide
unit = "phone" if PHONE_GUIDE else "word"
from .model import code_loss

ROUNDS = 30
PATIENCE = 4
PEAK_LR = 1e-4
WARMUP = 40


def learning_rate(epoch, update, decay):
    """One-based round and global optimizer update. Decay starts in round two."""
    if epoch < 1 or update < 1:
        raise ValueError("Invalid round or update")
    factor = 0.5 ** ((epoch - 1) / (ROUNDS - 1)) if decay else 1.0
    return PEAK_LR * min(1, update / WARMUP) * factor


def streak(old, previous, value):
    return old + 1 if previous is not None and value > previous else 0


def checkpoint(name, value):
    tmp = OUT / (name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(OUT / (name + ".pt"))


@torch.inference_mode()
def evaluate(m, items, names):
    totals = torch.zeros(9)
    for group in groups(names):
        x, y = batch(items, group, "mps")
        _, books, end = loss(m, x, y)
        totals += torch.cat([books, end[None]]).cpu() * len(group)
    totals /= len(names)
    return totals[:8].mean().item(), totals[:8].tolist(), totals[-1].item()


@torch.no_grad()
def preview(m, items, selected, epoch, guides=None, probes=None, *, folder=OUT, use_phone=PHONE_GUIDE):
    p = copy.deepcopy(m).cpu().eval()
    from torch.nn.utils.rnn import pad_sequence

    x = pad_sequence([items[k][0] for k in selected], batch_first=True)
    y, a, capped = p.generate(x)
    centers = p.center.cpu() if hasattr(p, "focus") else None
    if use_phone:
        # Separate measurement after free generation, without feeding back any targets.
        _, _, teacher = p(*batch(items, selected, "cpu"), inspect=True)
    clips = []
    arrays = {}
    for i, k in enumerate(selected):
        tokens, ref = items[k]
        out = y[i][y[i, :, 0] >= 0]
        n = len(out)
        att = a[i, :, :n, : len(tokens)]
        assert torch.allclose(att.sum(-1), torch.ones(4, n), atol=1e-4)
        hits = (out[: len(ref)] == ref[:n]).sum(-1)
        arrays[k] = out.numpy().astype("int16")
        clips.append(
            dict(
                attention=att.numpy().round(7).astype(float).round(7).tolist(),
                frames=n,
                match=hits.sum().item() / max(out.numel(), ref.numel()),
                hits=hits.tolist(),
                capped=bool(capped[i]),
            )
        )
        if centers is not None:
            last = int(tokens.gt(1).sum())-1
            clips[-1]["center"] = centers[i,:n].clamp(max=last).tolist()
        if use_phone:
            free = phone_guide.generated_heads(att, guides[k])
            forced = phone_guide.generated_heads(teacher[i, :, :len(ref), :len(tokens)], guides[k])
            clips[-1].update(phone_mass=float(free.mean()), phone_heads=free.tolist(),
                             teacher_heads=forced.tolist())
        elif guides:
            clips[-1]["word_mass"] = word_guide.generated_mass(att, guides[k])
    if probes:
        ids = pad_sequence([items[k][0] for k in probes], batch_first=True)
        generated, _, _ = p.generate(ids)
        val = {k: seq[seq[:, 0] >= 0].numpy().astype("int16")
               for k, seq in zip(probes, generated, strict=True)}
        np.savez_compressed(folder / f"val-{epoch}.npz", **val)
    np.savez_compressed(folder / f"pred-{epoch}.npz", **arrays)
    save(folder / f"map-{epoch}.json", dict(round=epoch, clips=clips))
    return float(np.mean([r["match"] for r in clips])), sum(r["capped"] for r in clips), (
        float(np.mean([r["phone_mass" if use_phone else "word_mass"] for r in clips])) if guides else None
    )


def fit(resume_until=None):
    limit = ROUNDS if resume_until is None else resume_until
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    assert torch.backends.mps.is_available()
    items, split, vocab, counts = data()
    train = split["train"]
    guides = guide.load_guides(items, train, vocab, counts) if GUIDED else None
    probes = sorted(split["validation"], key=lambda k: abs(counts[k]-96000))[:5] if GUIDED else None
    per_round, remainder = divmod(len(train), BATCH)
    assert not remainder
    near = sorted(train, key=lambda k: abs(counts[k] - 96000))
    selected = near[:5] if WIKI_ONLY else random.Random(SEED).sample(
        [k for k in train if abs(counts[k] - 96000) <= 480], 5
    )
    captions = json.loads((OUT / "display.json").read_text())
    symbols = {v: k for k, v in vocab.items()}
    preview_info = [
        dict(
            number=train.index(k) + 1,
            name=k,
            text=captions[k],
            labels=[symbols[j] for j in items[k][0].tolist()],
            expected=len(items[k][1]),
            seconds=counts[k] / 24000,
        )
        for k in selected
    ]
    if PHONE_GUIDE:
        for m in preview_info:
            m["overlaps"] = guides[m["name"]].numpy().round(6).tolist()
    assert all(m["labels"].count(" ") == len(m["text"].split()) for m in preview_info)
    source = Path(__file__) if resume_until is None else OUT / "launch-source/train.py"
    identity = dict(
        experiment=f"rasa-flat{BATCH}",
        branch="wiki-phone-loss" if WIKI_ONLY else (f"annealed-{unit}-loss" if GUIDED else "phonemes-no-timing"),
        dataset_hash=digest(OUT / "phones.jsonl") + digest(OUT / "targets.npz"),
        architecture_hash=hashlib.sha256(
            source.read_bytes() + Path(__file__).with_name("model.py").read_bytes()
            + (Path(guide.__file__).read_bytes() if GUIDED else b"")
        ).hexdigest(),
    )
    schedule = dict(kind="exponential" if LR_DECAY else "constant",
                    peak=PEAK_LR, warmup_updates=WARMUP, rounds=ROUNDS,
                    round_factor=learning_rate(2, WARMUP, LR_DECAY) / PEAK_LR,
                    final=learning_rate(ROUNDS, WARMUP, LR_DECAY))
    if LR_DECAY:
        identity["branch"] = "wiki-phone-loss-decay"
    label = (
        reserve_label(ROOT / "artifacts/monitor", identity)
        + (" · Wikipedia only" if WIKI_ONLY else "")
        + (" · LR decay" if LR_DECAY else "")
        + (" · Phoneme guidance" if PHONE_GUIDE else " · Word guidance" if WORD_GUIDE else " · Untimed Rasa")
        + f" · batch {BATCH} · {len(train)} train · {len(split['validation'])} validation · {len(split['heldout'])} held out"
    )
    mon = Monitor(ROOT / "artifacts/live")
    client = TelemetryClient(identity, mon.token)
    m = Model(len(vocab)).to("mps")
    opt = torch.optim.AdamW(m.parameters(), lr=PEAK_LR, betas=(0.9, 0.98), weight_decay=0.01, foreach=False)
    records = []
    step = rises = 0
    best = float("inf")
    best_round = 0
    if resume_until is not None:
        prior = json.loads((OUT / "status.json").read_text())
        info = json.loads((OUT / "info.json").read_text())
        ck = torch.load(OUT / "latest.pt", map_location="cpu", weights_only=True)
        records = prior["rounds"]
        step = ck["step"]
        if not (LR_DECAY and prior["state"] == "paused" and
                info["identity"] == identity == ck["identity"] and
                info["label"] == label and ck["vocab"] == vocab and
                ck["epoch"] == len(records) == records[-1]["round"] < limit and
                step == len(records)*per_round == prior["updates"] == records[-1]["updates"] and
                ck["lr_schedule"]["round_factor"] == schedule["round_factor"] and
                ck["optimizer"]["param_groups"][0]["lr"] == records[-1]["lr"] ==
                learning_rate(len(records), step, LR_DECAY) and
                selected == [c["name"] for c in info["clips"]] and
                probes == json.loads((OUT / "validation-preview.json").read_text())):
            raise RuntimeError("Resume checkpoint, training inputs or history mismatch")
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        torch.mps.set_rng_state(ck["gpu_rng"])
        best, best_round, rises = ck["best"], ck["best_round"], ck["rises"]
        backup = OUT / f"round-{len(records)}.pt"
        if not backup.exists():
            os.link(OUT / "latest.pt", backup)
        print("Restored", len(records), step, "updates, best", best, "rises", rises, flush=True)
        del ck
    elif (OUT / "status.json").exists():
        raise RuntimeError("Run directory already used")
    schedule.update(rounds=limit, final=learning_rate(limit, WARMUP, LR_DECAY))
    if probes:
        save(OUT / "validation-preview.json", probes)
    save(
        OUT / "info.json",
        dict(
            label=label,
            identity=identity,
            clips=preview_info,
            limit=limit,
            lr_schedule=schedule,
            batch=BATCH,
            validation_rises=PATIENCE,
            training=len(train),
            validation=len(split["validation"]),
            heldout=len(split["heldout"]),
            cap=CAP,
            guidance_unit=unit if GUIDED else None,
            guidance_weights=[guide.weight(n) for n in range(1, limit+1)] if GUIDED else [],
            params=sum(p.numel() for p in m.parameters()),
        ),
    )
    save(OUT / "vocab.json", vocab)
    with (OUT / "batches.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["group", "clip_id", "seconds"])
        for j, g in enumerate(groups(train), 1):
            for k in g:
                w.writerow([j, k, counts[k] / 24000])

    def send(phase, detail, metrics, state="running"):
        kwargs = dict(label=label, state=state, status=dict(phase=phase, detail=f"{detail} · target R{limit}"))
        save(
            OUT / "status.json",
            dict(
                phase=phase,
                limit=limit,
                detail=detail,
                state=state,
                updates=step,
                lr=opt.param_groups[0]["lr"],
                rounds=records,
                rises=rises,
                time=time.time(),
            ),
        )
        try:
            client.emit(step, metrics, **kwargs)
        except (ValueError, OSError):
            mon.ingest(dict(identity=identity, step=step, metrics=metrics, **kwargs))

    print(label, selected, flush=True)
    try:
        first_update = step
        for epoch in range(len(records) + 1, limit + 1):
            start = time.monotonic()
            m.train()
            acc = torch.zeros(9, device="mps")
            coef = guide.weight(epoch) if GUIDED else 0.
            guide_sum = torch.zeros(2, device="mps")
            seen = set()
            for j, g in enumerate(groups(train, epoch), 1):
                assert len(g) == BATCH and not seen.intersection(g)
                seen.update(g)
                lr = learning_rate(epoch, step + 1, LR_DECAY)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                if step == first_update:
                    before = m.cross.in_proj_weight.detach().clone()
                x, y = batch(items, g, "mps")
                if coef:
                    logits, stop, att = m(x, y, inspect=True)
                    obj, books, eos = code_loss(logits, stop, y)
                    if PHONE_GUIDE:
                        penalty, mass = phone_guide.loss(att, phone_guide.pack(guides, g, "mps"))
                    else:
                        penalty, mass = word_guide.word_loss(att, *word_guide.pack(guides, g, "mps"))
                    obj = obj + coef * penalty
                    guide_sum += torch.stack((penalty.detach(), mass))
                    del logits, stop, att, penalty
                else:
                    obj, books, eos = loss(m, x, y)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                acc += torch.cat((books, eos[None]))
                step += 1
                if step == first_update + 1:
                    assert not torch.equal(before, m.cross.in_proj_weight)
                    print(f"Verified first {BATCH}-clip GPU update", flush=True)
                if j == 1 or j % 8 == 0 or j == per_round:
                    phase = f"R{epoch} · batch {j}/{per_round}" if j < per_round else f"R{epoch} · evaluating"
                    send(
                        phase,
                        f"{len(seen)} / {len(train)} clips · running code loss {acc[:8].mean().item() / j:.4f}"
                        + (f" · {unit} loss weight {coef:.1f}" if GUIDED else ""),
                        dict(
                            lr=lr,
                            batch_size=BATCH,
                            training_clips=len(train),
                            unique_clips=min(len(train), step * BATCH),
                            presentations=step * BATCH,
                        ),
                    )
            assert seen == set(train)
            m.eval()
            tr = (acc / per_round).cpu()
            val, vbook, ve = evaluate(m, items, split["validation"])
            held, hbook, he = evaluate(m, items, split["heldout"])
            sim, caps, free_mass = preview(m, items, selected, epoch, guides, probes)
            penalty_mean, teacher_mass = (guide_sum / per_round).tolist()
            assert np.isfinite([val, held, sim, *tr.tolist(), ve, he]).all()
            rises = streak(rises, records[-1]["validation_loss"] if records else None, val)
            pause = rises >= PATIENCE or epoch == limit
            improved = val < best
            if improved:
                best, best_round = val, epoch
            state = dict(
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                lr_schedule=schedule,
                vocab=vocab,
                identity=identity,
                epoch=epoch,
                step=step,
                best=best,
                best_round=best_round,
                rises=rises,
                cpu_rng=torch.get_rng_state(),
                gpu_rng=torch.mps.get_rng_state(),
            )
            checkpoint("latest", state)
            if improved:
                tmp = OUT / "best.tmp"
                if tmp.exists():
                    tmp.unlink()
                os.link(OUT / "latest.pt", tmp)
                tmp.replace(OUT / "best.pt")
            log = dict(
                round=epoch,
                updates=step,
                lr=lr,
                train_loss=tr[:8].mean().item(),
                validation_loss=val,
                heldout_loss=held,
                train_stop_loss=tr[-1].item(),
                validation_stop_loss=ve,
                heldout_stop_loss=he,
                preview_match=sim,
                capped=caps,
                best_round=best_round,
                rises=rises,
                seconds=time.monotonic() - start,
            )
            for split_name, arr in [("train", tr[:8].tolist()), ("validation", vbook), ("heldout", hbook)]:
                log.update({f"{split_name}_book{i}": b for i, b in enumerate(arr, 1)})
            extra = {}
            if PHONE_GUIDE:
                log.update(phone_weight=coef, phone_loss=penalty_mean if coef else None,
                           weighted_phone_loss=coef*penalty_mean, preview_phone_mass=free_mass,
                           train_phone_mass=teacher_mass if coef else None)
                extra.update(guidance_loss=coef*penalty_mean)
            elif WORD_GUIDE:
                log.update(word_weight=coef, word_loss=penalty_mean if coef else None,
                           weighted_word_loss=coef*penalty_mean, preview_word_mass=free_mass,
                           train_word_mass=teacher_mass if coef else None)
                extra.update(guidance_loss=coef*penalty_mean, attention_word_mass_free_pct=100*free_mass)
                if coef:
                    extra["attention_word_mass_teacher_pct"] = 100*teacher_mass
            records.append(log)
            with (OUT / "metrics.tmp").open("w") as fp:
                w = csv.DictWriter(fp, fieldnames=list(log))
                w.writeheader()
                w.writerows(records)
            (OUT / "metrics.tmp").replace(OUT / "metrics.csv")
            phase = f"Round {epoch} complete"
            if pause:
                phase = f"Paused R{epoch} · " + (
                    "4 validation rises" if rises >= PATIENCE else "review point"
                )
            detail = f"Best validation {best:.4f} at R{best_round} · {rises}/4 consecutive rises"
            send(
                phase,
                detail,
                dict(
                    round=epoch,
                    lr=lr,
                    train_loss=log["train_loss"],
                    val_a_loss=val,
                    val_b_loss=held,
                    optimization_loss=log["train_loss"] + tr[-1].item() + coef*penalty_mean,
                    **extra,
                    eos_loss=tr[-1].item(),
                    early_stop_streak=rises,
                    free_running_accuracy=sim,
                    generation_samples=5,
                    cap_hit_pct=caps * 20,
                    round_seconds=log["seconds"],
                ),
                "paused" if pause else "running",
            )
            print(phase, log["train_loss"], val, held, sim, caps, log["seconds"], flush=True)
            if pause:
                break
    except BaseException as ex:
        send(
            "Interrupted", type(ex).__name__, {}, "paused" if isinstance(ex, KeyboardInterrupt) else "failed"
        )
        raise
    from .audio import listen

    listen(best_round, epoch)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-until", type=int)
    fit(parser.parse_args().resume_until)
