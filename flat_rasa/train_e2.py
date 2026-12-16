"""Four-codebook experiment with a recorded-first diagnostic at each completed round."""

import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from clean_tts.live import save
from streaming_tts.monitoring import Monitor, TelemetryClient
from streaming_tts.run_naming import reserve_label

from . import e2b_data, e2c, e2d, tuned
from .depth_model import weighted_code_loss
from .e2_model import BOOKS, FourBookModel
from .experiment_zero import read, write_csv
from .model import CAP, SEED, batch, code_loss, data, groups, loss
from .phone_guide import load_guides, pack
from .position import POSITION_WEIGHT
from .prepare import digest
from .settings import BATCH, LR_DECAY, OUT, ROOT
from .train import PATIENCE, learning_rate, preview, streak
from .train_depth import E1, checkpoint

RUN = E1.parent / "e2"
LIMIT = 50


@torch.inference_mode()
def evaluate(m, items, names):
    m.eval()
    device = next(m.parameters()).device
    books_count = items[names[0]][1].size(-1)
    totals = np.zeros(books_count + 1)
    swapped = blank = hits = count = 0
    for keys in groups(names):
        x, y = batch(items, keys, device)
        logits, stop = m(x, y)
        _, books, end = code_loss(logits, stop, y)
        totals += torch.cat([books, end[None]]).cpu().numpy() * len(keys)
        target = y[:, :, 0]
        live = target.ne(-100)
        hits += int((logits[:, :, 0].argmax(-1) == target).sum())
        count += int(live.sum())
        prev = tuned.history(y, books_count)

        def first_loss(memory, prev=prev, target=target, live=live):
            h, _ = m.decode(memory, None, prev)
            ce = F.cross_entropy(m.first(h).transpose(1, 2), target, reduction="none")
            return float((ce.sum(1) / live.sum(1)).sum())

        other = x.roll(1, 0)
        assert not (x == other).all(1).any()
        encoded, tokens = m.encode(other)
        swapped += first_loss((encoded, tokens))
        # One visible zero vector, no content, length or timing. Avoid all-masked NaNs.
        blank += first_loss((torch.zeros_like(encoded[:, :1]), torch.ones_like(tokens[:, :1])))
    totals /= len(names)
    first = totals[0]
    return dict(
        validation_loss=float(totals[:-1].mean()),
        validation_details=float(totals[1:4].mean()),
        validation_stop_loss=float(totals[-1]),
        accuracy_book1_pct=100 * hits / count,
        swap_gap=float(swapped / len(names) - first),
        blank_gap=float(blank / len(names) - first),
        **{f"validation_book{i}": float(v) for i, v in enumerate(totals[:-1], 1)},
    )


def free_metrics(pred, ref):
    a, b = pred[:, 0], ref[:, 0]
    n = min(len(a), len(b))
    return dict(
        repeat_pct=100 * float(np.mean(a[1:] == a[:-1])) if len(a) > 1 else 0.0,
        cap=int(len(a) == CAP),
        duration_mae=abs(len(a) - len(b)) * 0.08,
        distinct_ratio=len(np.unique(a)) / len(a),
        real_distinct_ratio=len(np.unique(b)) / len(b),
        match_book1_pct=100 * int((a[:n] == b[:n]).sum()) / max(len(a), len(b)),
    )


@torch.inference_mode()
def probe(m, items, selected, probes, n, guides, r, folder=RUN):
    m.preview_seed = SEED + 1
    sim, _, mass = preview(m, items, selected, n, guides, probes, folder=folder, use_phone=True)
    r.update(preview_match=sim, preview_phone_mass=mass, phone_weight=0.0)
    if isinstance(m, FourBookModel):
        p = copy.deepcopy(m).cpu().eval()
        x, y = batch(items, selected, "cpu")
        oracle, _, _ = p.generate(x, real_first=y[:, :, 0], seed=SEED + 1)
        saved = {}
        for i, k in enumerate(selected):
            a = oracle[i, : len(items[k][1])]
            assert torch.equal(a[:, 0], items[k][1][:, 0])
            saved[k] = a.numpy().astype("int16")
        np.savez_compressed(folder / f"oracle-{n}.npz", **saved)
    rows = []
    for split, keys, name in [("train", selected, "pred"), ("validation", probes, "val")]:
        with np.load(folder / f"{name}-{n}.npz") as z:
            group = [free_metrics(z[k], items[k][1].numpy()) for k in keys]
            for k, v in zip(keys, group, strict=True):
                rows.append(
                    dict(
                        round=n,
                        split=split,
                        clip_id=k,
                        frames=len(z[k]),
                        reference_frames=len(items[k][1]),
                        **v,
                    )
                )
            for key in group[0]:
                values = [v[key] for v in group]
                r[split + "_" + key] = sum(values) if key == "cap" else float(np.mean(values))
    return rows


def main(arm="e2"):
    assert arm in ("e2", "e1b", "e2b", "e2c", "e2d")
    adjusted = arm != "e2"
    causal_audio = arm == "e2d"
    adaptive = arm in ("e2c", "e2d")
    extra_audio = arm in ("e2b", "e2c", "e2d")
    limit = e2c.ROUNDS if adaptive else LIMIT
    updates = 59 * limit
    hide = arm == "e1b"
    folder = E1.parent / arm
    books_count = 8 if arm == "e1b" else BOOKS
    book_weights = [1.0] + [0.1] * (books_count - 1)
    position_weight = tuned.WEIGHT if adjusted else POSITION_WEIGHT
    if extra_audio:
        position_weight = e2b_data.POSITION_WEIGHT
        book_weights = e2b_data.WEIGHTS
    clip_norm = tuned.CLIP if adjusted else 1.0
    assert LIMIT == tuned.ROUNDS
    assert BATCH == 8 and LR_DECAY and torch.backends.mps.is_available()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    raw, split, vocab, counts = data()
    items = {k: (x, y[:, :books_count].contiguous()) for k, (x, y) in raw.items()}
    del raw
    guides = load_guides(items, split["train"], vocab, counts)
    old = read(E1 / "info.json")
    assert old["identity"]["dataset_hash"] == digest(OUT / "phones.jsonl") + digest(OUT / "targets.npz")
    selected = [c["name"] for c in old["clips"]]
    probes = read(E1 / "validation-preview.json")
    assert set(selected) <= set(split["train"]) and set(probes) <= set(split["validation"])
    if not extra_audio:
        assert old["weights"]["e1"][:books_count] == book_weights
    else:
        frames, manifest = e2b_data.load_extra(set(split["train"]))
        share = len(frames) / sum(r["frames"] for r in manifest)
        assert sum(len(items[k][1]) for k in split["train"]) == sum(r["frames"] for r in manifest) - len(
            frames
        )
    baseline = E1.parent / "e2b" if adaptive else E1
    orders = read(baseline / "status.json")["rounds"]
    folder.mkdir(exist_ok=True)
    if (folder / "status.json").exists() or (folder / "latest.pt").exists():
        raise RuntimeError("E2 already exists, refusing to overwrite training")
    source = folder / "launch-source"
    source.mkdir(exist_ok=True)
    files = [
        "tuned",
        "e2c",
        "e2b_data",
        "e2_model",
        "train_e2",
        "depth_model",
        "model",
        "position",
        "train",
        "phone_guide",
        "e2_audio",
        "e2_score",
    ]
    if causal_audio:
        files.append("e2d")
    for f in files:
        shutil.copyfile(Path(__file__).with_name(f + ".py"), source / (f + ".py"))
    identity = dict(
        old["identity"],
        branch="wiki-phone-loss-" + arm,
        architecture_hash=hashlib.sha256(
            b"".join((source / (f + ".py")).read_bytes() for f in files)
        ).hexdigest(),
    )
    if extra_audio:
        save(folder / "depth-data.json", manifest)
        identity["dataset_hash"] = hashlib.sha256(
            (old["identity"]["dataset_hash"] + digest(folder / "depth-data.json")).encode()
        ).hexdigest()
    label = (
        reserve_label(ROOT / "artifacts/monitor", identity)
        + f" · {arm.upper()} · {books_count} books · "
        + ("CER with recorded first code" if books_count == 4 else "Validation speech")
    )
    info = dict(
        old,
        label=label,
        identity=identity,
        weights={arm: book_weights},
        codebooks=books_count,
        position_weight=position_weight,
        limit=limit,
        selection="validation_book1",
        guidance_weights=[0] * limit,
        lr_schedule=dict(
            kind="exponential", rates=[learning_rate(n, n * 59, True) for n in range(1, limit + 1)]
        ),
    )
    panels = tuned.expanded_panels(split, selected, probes)
    if adjusted:
        info.update(
            lr_schedule=dict(
                kind="cosine",
                rates=[tuned.rate(n * 59, updates) for n in range(1, limit + 1)],
                warmup=tuned.WARMUP,
                peak=tuned.PEAK,
                total_updates=updates,
                final=tuned.rate(updates, updates),
            ),
            dropout=tuned.DROPOUT,
            history_hiding=tuned.HIDE if hide else 0.0,
            weight_decay=tuned.DECAY,
            clip_norm=clip_norm,
            bucket_size=tuned.BUCKET if hide else 8,
            panels=panels,
            early_stop_metric="validation_book1",
        )
        shutil.copyfile(OUT / "display.json", folder / "display.json")
    if extra_audio:
        info.update(
            depth_clips=len(manifest),
            audio_only_clips=2200,
            extra_frames=len(frames),
            audio_only_detail_share=share,
            history_hiding=0.0,
            depth_extra_context="zero",
            base_dataset_hash=old["identity"]["dataset_hash"],
        )
    if adaptive:
        ref = read(baseline / "info.json")
        assert ref["identity"]["dataset_hash"] == identity["dataset_hash"]
        assert ref["weights"]["e2b"] == book_weights and ref["panels"] == panels
        for field in (
            "seed",
            "batch",
            "bucket_size",
            "history_hiding",
            "clip_norm",
            "dropout",
            "weight_decay",
            "top_k",
            "temperature",
            "depth_extra_context",
            "audio_only_detail_share",
            "selection",
        ):
            assert info[field] == ref[field], field
        info.update(
            position_weight=None,
            position_ratio=e2c.RATIO,
            position_mode="detached_code_ratio",
            speech_keys=panels["train"][: e2c.COUNT],
            speech_rounds=list(range(e2c.EVERY, limit + 1, e2c.EVERY)),
        )
    if causal_audio:
        control = read(E1.parent / "e2c" / "info.json")
        for field in ("lr_schedule", "speech_keys", "speech_rounds", "position_ratio", "panels"):
            assert info[field] == control[field], field
        assert info["weights"]["e2d"] == control["weights"]["e2c"]
        assert info["identity"]["dataset_hash"] == control["identity"]["dataset_hash"]
        info["depth_extra_context"] = "causal_audio_round_start_detached"
    save(folder / "info.json", info)
    save(folder / "validation-preview.json", probes)
    mon = Monitor(ROOT / "artifacts/live")
    client = TelemetryClient(identity, mon.token)
    m = (tuned.build(books_count, len(vocab)) if adjusted else FourBookModel(len(vocab))).to("mps")
    opt = torch.optim.AdamW(
        m.parameters(),
        lr=0.0001,
        betas=(0.9, 0.98),
        weight_decay=tuned.DECAY if adjusted else 0.01,
        foreach=False,
    )
    weights = torch.tensor(book_weights, device="mps")
    step = rises = best_round = 0
    best = float("inf")
    records = []
    clips = []

    def publish(phase, detail, metrics, state="running"):
        kw = dict(label=label, state=state, status=dict(phase=phase, detail=detail))
        save(
            folder / "status.json",
            dict(
                state=state,
                phase=phase,
                detail=detail,
                updates=step,
                time=time.time(),
                rises=rises,
                limit=limit,
                rounds=records,
                lr=lr,
            ),
        )
        try:
            client.emit(step, metrics, **kw)
        except (OSError, ValueError):
            mon.ingest(dict(identity=identity, step=step, metrics=metrics, **kw))

    for n in range(1, limit + 1):
        tick = time.monotonic()
        batches = (tuned.buckets if hide else groups)(split["train"], n)
        order = hashlib.sha256(json.dumps(batches).encode()).hexdigest()
        assert len(batches) == 59 and sorted(k for g in batches for k in g) == sorted(split["train"])
        if not hide:
            assert order == orders[n - 1]["order_hash"]
        if extra_audio:
            contexts = [None] * 59
            if causal_audio:
                h = e2d.audio_context(m, frames, manifest)
                indices = e2b_data.frame_batches(torch.arange(len(frames)), n)
                extras = [frames[i] for i in indices]
                contexts = [h[i] for i in indices]
                del h
            else:
                extras = e2b_data.frame_batches(frames, n)
            extra_total = torch.zeros(3, device="mps")
        norms = []
        alignment = []
        hidden = torch.zeros(2, device="mps")
        parts = books_count
        m.train()
        totals = torch.zeros(parts + 3, device="mps")
        for j, keys in enumerate(batches, 1):
            lr = tuned.rate(step + 1, updates) if adjusted else learning_rate(n, step + 1, True)
            opt.param_groups[0]["lr"] = lr
            x, y = batch(items, keys, "mps")
            opt.zero_grad(set_to_none=True)
            if j == 1:
                params = [
                    m.first[-1].weight,
                    m.cross.in_proj_weight,
                    m.focus.step.weight,
                ]
                history = m.history.base if hide else m.history
                if books_count == 4:
                    params += [e.weight for e in history.embeddings] + [h.weight for h in m.depth.heads]
                else:
                    params += [history.weight, m.rest[-1].weight]
                before = [p.detach().clone() for p in params]
            if hide:
                m.history.hide = tuned.history_mask(y)
                hidden += torch.stack([m.history.hide.sum(), y[:, 1:, 0].ne(-100).sum()])
            logits, stop = m(x, y)
            if extra_audio:
                obj, books, eos = e2b_data.joint_loss(logits, stop, y, weights, share)
            else:
                obj, books, eos = weighted_code_loss(logits, stop, y, weights)
            pos = m.alignment_loss(pack(guides, keys, "mps"))
            if adaptive:
                # Audio-only gradient is accumulated once. Include its detached scalar in
                # the scaling denominator's counterpart, without a second backward pass.
                detail = e2b_data.update_depth(
                    m.depth, extras[j - 1].to("mps"), weights, share, context=contexts[j - 1]
                )
                extra_total += detail * len(extras[j - 1])
                code = obj + share * (detail * weights[1:]).sum() / weights.sum()
                w, penalty = e2c.scale(code, pos)
                obj = code + penalty
                alignment.append(
                    torch.stack([w, code.detach(), penalty.detach(), penalty.detach() / obj.detach()])
                )
                obj.backward()
            else:
                obj = obj + position_weight * pos
                obj.backward()
                if extra_audio:
                    detail = e2b_data.update_depth(m.depth, extras[j - 1].to("mps"), weights, share)
                    extra_total += detail * len(extras[j - 1])
                    obj = obj.detach() + share * (detail * weights[1:]).sum() / weights.sum()
            norms.append(
                torch.nn.utils.clip_grad_norm_(m.parameters(), clip_norm, error_if_nonfinite=True).detach()
            )
            opt.step()
            totals += torch.cat([books, eos[None], pos.detach()[None], obj.detach()[None]])
            del logits, obj, pos
            step += 1
            if j == 1:
                assert all(not torch.equal(a, b) for a, b in zip(before, params, strict=True))
                del before
                print("Verified update on MPS", n, step, flush=True)
            if j == 1 or j % 10 == 0 or j == 59:
                publish(
                    f"{arm.upper()} R{n} · batch {j}/59",
                    f"{j * 8}/472 · {books_count} codebooks · target R{limit}",
                    dict(
                        batch_size=8,
                        training_clips=472,
                        presentations=step * 8,
                        unique_clips=min(472, step * 8),
                        lr=lr,
                    ),
                )
        if hide:
            m.history.hide = None
        r = dict(round=n, updates=step, lr=lr, order_hash=order, **evaluate(m, items, split["validation"]))
        with torch.inference_mode():
            _, held, _ = loss(m, *batch(items, split["heldout"], "mps"))
        tr = totals.cpu() / 59
        r.update(
            train_loss=float(tr[:parts].mean()),
            heldout_loss=float(held.mean()),
            position_loss=float(tr[parts + 1]),
            optimization_loss=float(tr[parts + 2]),
            train_minus_validation_book1=float(tr[0]) - r["validation_book1"],
            **{f"train_book{i}": float(t) for i, t in enumerate(tr[:parts], 1)},
        )
        if adjusted:
            grad = torch.stack(norms).float().cpu().numpy()
            r.update(
                grad_pre=float(np.median(grad)),
                grad_min=float(grad.min()),
                grad_max=float(grad.max()),
                grad_post=float(np.median(np.minimum(grad, clip_norm))),
                clip_pct=100 * float(np.mean(grad > clip_norm)),
                hidden_pct=100 * float(hidden[0] / hidden[1]) if hide else 0.0,
                position_share_pct=100 * position_weight * r["position_loss"] / r["optimization_loss"],
                **tuned.focus_errors(m, items, split["train"], guides, books_count),
            )
            r.update(
                targets_met=int(
                    r["focus_mae"] < 0.5
                    and r["validation_book1"] < 4.9
                    and r["swap_gap"] > 0.6
                    and len(records) >= 3
                    and r["validation_book1"] < records[-3]["validation_book1"]
                )
            )
        if adaptive:
            a = torch.stack(alignment).cpu().numpy()
            assert np.isfinite(a).all()
            r.update(
                position_weight_mean=float(a[:, 0].mean()),
                position_weight_min=float(a[:, 0].min()),
                position_weight_max=float(a[:, 0].max()),
                code_with_eos=float(a[:, 1].mean()),
                weighted_position_loss=float(a[:, 2].mean()),
                position_share_pct=float(100 * a[:, 2].sum() / a[:, 1:3].sum()),
                position_share_min_pct=float(100 * a[:, 3].min()),
                position_share_max_pct=float(100 * a[:, 3].max()),
                share_outside=int(((a[:, 3] < 0.05) | (a[:, 3] > 0.1)).sum()),
            )
        if extra_audio:
            means = extra_total.cpu() / len(frames)
            r["extra_train_details"] = float(means.mean())
            r["wiki_train_details"] = float(tr[1:4].mean())
            for i in range(1, 4):
                r[f"audio_only_book{i + 1}"] = float(means[i - 1])
                r[f"combined_book{i + 1}"] = float((1 - share) * tr[i] + share * means[i - 1])
            r["train_details"] = (1 - share) * r["wiki_train_details"] + share * r["extra_train_details"]
            r["train_details_under_5"] = int(r["train_details"] < 5)
        clips.extend(probe(m, items, selected, probes, n, guides, r, folder))
        if adaptive:
            if n in info["speech_rounds"]:
                e2c.paired_codes(m, items, info["speech_keys"], folder, n)
        elif adjusted and n % 10 == 0:
            tuned.expanded_codes(m, items, panels, folder, n)
        r["validation_details"] = float(np.mean([r[f"validation_book{i}"] for i in range(2, parts + 1)]))
        improved = r["validation_book1"] < best
        if improved:
            best, best_round = r["validation_book1"], n
        rises = streak(rises, records[-1]["validation_book1"] if records else None, r["validation_book1"])
        r.update(best_round=best_round, rises=rises, seconds=time.monotonic() - tick)
        checkpoint(
            folder,
            dict(
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                epoch=n,
                step=step,
                vocab=vocab,
                arm=arm,
                identity=identity,
                weights=book_weights,
                best=best,
                best_round=best_round,
                rises=rises,
                lr_schedule=info["lr_schedule"],
                gpu_rng=torch.mps.get_rng_state(),
                cpu_rng=torch.get_rng_state(),
            ),
            improved,
        )
        if n % (5 if adaptive else 10) == 0:
            (folder / f"round-{n}.pt").hardlink_to(folder / "latest.pt")
        records.append(r)
        write_csv(folder / "metrics.csv", records)
        write_csv(folder / "free-clips.csv", clips)
        pause = n == limit or rises >= PATIENCE
        detail = (
            f"Book 1 loss {r['validation_book1']:.4f} · Details {r['validation_details']:.4f}"
            f" · Swap {r['swap_gap']:.3f} · Best R{best_round}"
        )
        if adaptive:
            detail += f" · Position share {r['position_share_pct']:.2f}%"
        publish(
            f"{arm.upper()} R{n} · " + ("paused" if pause else "complete"),
            detail,
            dict(
                round=n,
                **({k: r[k] for k in ("grad_pre", "grad_post", "clip_pct")} if adjusted else {}),
                lr=lr,
                train_loss=r["train_loss"],
                val_a_loss=r["validation_loss"],
                val_b_loss=r["heldout_loss"],
                optimization_loss=r["optimization_loss"],
                text_swap_delta_pct=100 * r["swap_gap"] / r["validation_book1"],
                repetition_pct=r["validation_repeat_pct"],
                early_stop_streak=rises,
                round_seconds=r["seconds"],
                teacher_forced_accuracy=r["accuracy_book1_pct"] / 100,
                free_running_accuracy=r["validation_match_book1_pct"] / 100,
                cap_hit_pct=20 * r["validation_cap"],
                generation_samples=5,
            ),
            "paused" if pause else "running",
        )
        print(n, detail, flush=True)
        if pause:
            break


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["e2", "e1b", "e2b", "e2c", "e2d"], default="e2")
    main(parser.parse_args().arm)
