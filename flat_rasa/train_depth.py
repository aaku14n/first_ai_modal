"""E1 and matched equal-weight control. One shared order of duration-bucketed batches."""

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from clean_tts.live import save
from streaming_tts.monitoring import Monitor, TelemetryClient
from streaming_tts.run_naming import reserve_label

from .depth_model import PreviewModel, weighted_code_loss
from .experiment_zero import DEST, SOURCE, evaluate, read, write_csv
from .model import SEED, batch, data, groups, loss
from .phone_guide import load_guides, pack
from .position import POSITION_WEIGHT
from .prepare import digest
from .settings import BATCH, LR_DECAY, OUT, ROOT
from .train import PATIENCE, learning_rate, preview, streak

E1 = DEST.parent / "e1"
ROUNDS = 30
WEIGHTS = {"e1": [1.0] + [0.1] * 7, "equal": [1.0] * 8}


def checkpoint(folder, state, improved):
    torch.save(state, folder / "latest.tmp")
    (folder / "latest.tmp").replace(folder / "latest.pt")
    if improved:
        (folder / "best.tmp").hardlink_to(folder / "latest.pt")
        (folder / "best.tmp").replace(folder / "best.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-to", type=int)
    resume = parser.parse_args().resume_to
    limit = resume or ROUNDS
    assert LR_DECAY and BATCH == 8 and torch.backends.mps.is_available()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    items, split, vocab, counts = data()
    guides = load_guides(items, split["train"], vocab, counts)
    ref = read(SOURCE / "info.json")
    start = read(DEST / "config.json")
    selected, probes = start["train"], start["probes"]
    assert selected == [r["name"] for r in ref["clips"]] and probes == read(
        SOURCE / "validation-preview.json"
    )
    assert ref["identity"]["dataset_hash"] == digest(OUT / "phones.jsonl") + digest(OUT / "targets.npz")
    assert len(set(split["validation"]) & set(split["train"])) == 0
    identity = dict(
        ref["identity"],
        branch="wiki-phone-loss-e1",
        architecture_hash=hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("depth_model.py").read_bytes()
            + ref["identity"]["architecture_hash"].encode()
        ).hexdigest(),
    )
    if resume:
        previous = read(E1 / "status.json")
        old = read(E1 / "info.json")
        assert previous["state"] == "paused" and len(previous["rounds"]) < limit
        assert old["identity"]["dataset_hash"] == identity["dataset_hash"]
        assert old["weights"] == WEIGHTS and old["clips"] == ref["clips"]
        assert read(E1 / "validation-preview.json") == probes
        identity = old["identity"]
    else:
        E1.mkdir(parents=True)
        (E1 / "equal").mkdir()
    label = (
        reserve_label(ROOT / "artifacts/monitor", identity)
        + " · Wikipedia · E1 · First codebook weighting · batch 8"
    )
    if resume:
        label = old["label"]
    monitor = Monitor(ROOT / "artifacts/live")
    client = TelemetryClient(identity, monitor.token)
    rates = [learning_rate(n, n * 59, True) for n in range(1, limit + 1)]
    info = dict(
        identity=identity,
        label=label,
        seed=SEED,
        batch=BATCH,
        training=472,
        validation=56,
        heldout=1,
        clips=ref["clips"],
        limit=limit,
        cap=ref["cap"],
        guidance_weights=[0] * limit,
        guidance_unit="phone",
        position_weight=POSITION_WEIGHT,
        focus_sigma=2.0,
        lr_schedule=dict(kind="exponential", rates=rates),
        weights=WEIGHTS,
        selection="validation_book1",
        validation_rises=PATIENCE,
        temperature=0.8,
        top_k=50,
    )
    if not resume:
        save(E1 / "info.json", info)
        save(E1 / "validation-preview.json", probes)
        for name in ("phones.jsonl", "display.json"):
            shutil.copyfile(OUT / name, E1 / name)
        (E1 / "transcripts").mkdir()
        for key in probes:
            shutil.copyfile(SOURCE / "transcripts" / f"0-{key}.json", E1 / "transcripts" / f"0-{key}.json")
    net = PreviewModel(len(vocab))
    nets = {"e1": net.to("mps"), "equal": copy.deepcopy(net)}
    assert all(
        torch.equal(a, b) and a is not b
        for a, b in zip(net.parameters(), nets["equal"].parameters(), strict=True)
    )
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=0.0001, betas=(0.9, 0.98), weight_decay=0.01, foreach=False)
        for k, m in nets.items()
    }
    weights = {k: torch.tensor(w, device="mps") for k, w in WEIGHTS.items()}
    best = {k: float("inf") for k in nets}
    best_round = {}
    step = rises = 0
    records = []

    restored = {}
    if resume:
        records = previous["rounds"]
        step = len(records) * 59
        rises = records[-1]["rises"]
        for arm, m in nets.items():
            folder = E1 if arm == "e1" else E1 / "equal"
            ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
            assert ck["identity"] == identity and ck["arm"] == arm and ck["vocab"] == vocab
            assert ck["weights"] == WEIGHTS[arm] and ck["step"] == 59 * ck["epoch"]
            assert ck["epoch"] in (len(records), len(records) + 1)
            restored[arm] = ck["epoch"]
            best[arm], best_round[arm] = ck["best"], ck["best_round"]
            m.load_state_dict(ck["model"])
            opts[arm].load_state_dict(ck["optimizer"])
            if ck["epoch"] == len(records):
                cpu, gpu = ck["cpu_rng"], ck["gpu_rng"]
            else:
                next_gpu = ck["gpu_rng"]
            del ck
        assert restored["equal"] == len(records)
        torch.set_rng_state(cpu)
        torch.mps.set_rng_state(gpu)
        print("Restored", restored, flush=True)
    save(E1 / "info.json", info)

    def publish(phase, detail, metrics, state="running"):
        save(
            E1 / "status.json",
            dict(
                state=state,
                phase=phase,
                detail=f"{detail} · target R{limit}",
                updates=step,
                time=time.time(),
                rises=rises,
                limit=limit,
                rounds=records,
                lr=lr,
            ),
        )
        kw = dict(state=state, label=label, status=dict(phase=phase, detail=f"{detail} · target R{limit}"))
        try:
            client.emit(step, metrics, **kw)
        except (OSError, ValueError):
            monitor.ingest(dict(identity=identity, step=step, metrics=metrics, **kw))

    print("Starting paired comparison", label, flush=True)
    for epoch in range(len(records) + 1, limit + 1):
        catchup = restored.get("e1") == epoch
        tick = time.monotonic()
        batches = groups(split["train"], epoch)
        assert len(batches) == 59 and len({k for g in batches for k in g}) == 472
        totals = {k: torch.zeros(11, device="mps") for k in nets}
        for m in nets.values():
            m.train()
        for j, keys in enumerate(batches, 1):
            lr = learning_rate(epoch, step + 1, True)
            x, y = batch(items, keys, "mps")
            target = pack(guides, keys, "mps")
            rng = torch.mps.get_rng_state()
            for arm, m in nets.items():
                if catchup and arm == "e1":
                    continue
                if arm == "equal":
                    torch.mps.set_rng_state(rng)
                opt = opts[arm]
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                if j == 1:
                    before = m.first[-1].weight.detach().clone()
                logits, stop = m(x, y)
                obj, books, eos = weighted_code_loss(logits, stop, y, weights[arm])
                pos = m.alignment_loss(target)
                obj = obj + POSITION_WEIGHT * pos
                obj.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                totals[arm] += torch.cat((books, eos[None], pos.detach()[None], obj.detach()[None]))
                if j == 1:
                    assert not torch.equal(before, m.first[-1].weight)
                del logits, stop, obj, pos
            step += 1
            if j == 1:
                print("Verified update", epoch, "control only" if catchup else "both", flush=True)
            if step == 1:
                torch.testing.assert_close(totals["e1"][:10], totals["equal"][:10], atol=1e-5, rtol=1e-5)
                print("Both first updates verified, identical input losses", flush=True)
            if catchup:
                continue
            if j == 1 or j % 10 == 0 or j == 59:
                publish(
                    f"E1 R{epoch} · batch {j}/59",
                    f"Matched control · {j * 8} of 472 clips",
                    dict(
                        batch_size=BATCH,
                        training_clips=472,
                        presentations=step * 8,
                        unique_clips=min(472, step * 8),
                        lr=lr,
                    ),
                )
        r = dict(
            round=epoch,
            updates=step,
            lr=lr,
            order_hash=hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
        )
        if catchup:
            print(
                "Control RNG matches weighted", torch.equal(torch.mps.get_rng_state(), next_gpu), flush=True
            )
            torch.mps.set_rng_state(next_gpu)
        improved = {}
        for arm, m in nets.items():
            v = evaluate(m, items, split["validation"])
            with torch.inference_mode():
                _, held, _ = loss(m, *batch(items, split["heldout"], "mps"))
            tr = totals[arm].cpu() / 59
            prefix = "" if arm == "e1" else "equal_"
            for key, val in dict(
                validation_loss=v["validation_loss"],
                validation_stop_loss=v["stop_loss"],
                swap_gap=v["swap_gap"],
                heldout_loss=held.mean().item(),
                train_loss=tr[:8].mean().item(),
                position_loss=tr[9].item(),
                optimization_loss=tr[10].item(),
            ).items():
                r[prefix + key] = val
            for i, b in enumerate(v["books"], 1):
                r[f"{prefix}validation_book{i}"] = b
                r[f"{prefix}train_book{i}"] = tr[i - 1].item()
            improved[arm] = v["books"][0] < best[arm]
            if improved[arm]:
                best[arm] = v["books"][0]
                best_round[arm] = epoch
            r[prefix + "best_round"] = best_round[arm]
        if catchup:
            for field in [
                "train_loss",
                "position_loss",
                "optimization_loss",
                *[f"train_book{i}" for i in range(1, 9)],
            ]:
                r[field] = None
            saved = read(E1 / f"map-{epoch}.json")["clips"]
            sim = float(np.mean([c["match"] for c in saved]))
            caps = sum(c["capped"] for c in saved)
            mass = float(np.mean([c["phone_mass"] for c in saved]))
        else:
            net.preview_seed = SEED + 1
            sim, caps, mass = preview(net, items, selected, epoch, guides, probes, folder=E1)
        rises = streak(rises, records[-1]["validation_loss"] if records else None, r["validation_loss"])
        with np.load(E1 / f"val-{epoch}.npz") as z:
            repeat = np.mean([np.mean(z[k][1:, 0] == z[k][:-1, 0]) if len(z[k]) > 1 else 0.0 for k in probes])
            error = np.mean([abs(len(z[k]) - len(items[k][1])) * 0.08 for k in probes])
        r.update(
            rises=rises,
            capped=caps,
            preview_match=sim,
            preview_phone_mass=mass,
            phone_weight=0.0,
            repeat_pct=float(100 * repeat),
            duration_mae=float(error),
            seconds=time.monotonic() - tick,
        )
        for arm, m in nets.items():
            if catchup and arm == "e1":
                continue
            checkpoint(
                E1 if arm == "e1" else E1 / "equal",
                dict(
                    model=m.state_dict(),
                    optimizer=opts[arm].state_dict(),
                    epoch=epoch,
                    step=step,
                    vocab=vocab,
                    arm=arm,
                    identity=identity,
                    weights=WEIGHTS[arm],
                    best=best[arm],
                    best_round=best_round[arm],
                    rises=rises,
                    lr_schedule=info["lr_schedule"],
                    gpu_rng=torch.mps.get_rng_state(),
                    cpu_rng=torch.get_rng_state(),
                ),
                improved[arm],
            )
            if epoch % 10 == 0 or catchup:
                folder = E1 if arm == "e1" else E1 / "equal"
                saved_path = folder / f"round-{epoch}.pt"
                if not saved_path.exists():
                    saved_path.hardlink_to(folder / "latest.pt")
        records.append(r)
        write_csv(E1 / "metrics.csv", records)
        pause = epoch == limit or rises >= PATIENCE
        detail = (
            f"First code validation {r['validation_book1']:.4f} · equal {r['equal_validation_book1']:.4f}"
            f" · swap gap {r['swap_gap']:.3f} · best R{best_round['e1']}"
        )
        publish(
            f"E1 R{epoch} · " + ("paused" if pause else "complete"),
            detail,
            dict(
                round=epoch,
                lr=lr,
                train_loss=r["train_loss"],
                val_a_loss=r["validation_loss"],
                val_b_loss=r["heldout_loss"],
                optimization_loss=r["optimization_loss"],
                text_swap_delta_pct=100 * r["swap_gap"] / r["validation_book1"],
                repetition_pct=r["repeat_pct"],
                early_stop_streak=rises,
                round_seconds=r["seconds"],
                free_running_accuracy=sim,
                cap_hit_pct=20 * caps,
                generation_samples=5,
            ),
            "paused" if pause else "running",
        )
        print(epoch, detail, flush=True)
        if pause:
            break


if __name__ == "__main__":
    main()
