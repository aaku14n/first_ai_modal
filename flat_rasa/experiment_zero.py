"""Paired R80 decoding comparison. Run with the Wikipedia batch-eight decay settings."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from clean_tts.live import save

from .depth_model import SamplingPositionModel
from .model import SEED, batch, data, groups, loss
from .prepare import digest
from .settings import BATCH, LR_DECAY, OUT

SOURCE = OUT.parent / "wiki-recovery-r50" / "position"
DEST = OUT.parent / "wiki-depth" / "e0"


def read(p):
    return json.loads(p.read_text())


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def metrics(name, split, mode, y, ref, capped):
    b = y[:, 0]
    return dict(
        clip=name,
        split=split,
        mode=mode,
        expected_frames=len(ref),
        generated_frames=len(y),
        repeated_pct=100 * float(np.mean(b[1:] == b[:-1])) if len(b) > 1 else 0.0,
        limit=int(capped),
        duration_error_s=abs(len(y) - len(ref)) * 0.08,
    )


@torch.inference_mode()
def evaluate(model, items, names):
    if len(names) % BATCH or BATCH < 2:
        raise ValueError("The text swap check needs full multi-clip validation batches")
    totals = torch.zeros(9, dtype=torch.float64)
    wrong = 0.0
    device = next(model.parameters()).device
    model.eval()
    for keys in groups(names):
        x, y = batch(items, keys, device)
        swapped = x.roll(1, 0)
        if (x == swapped).all(1).any():
            raise ValueError("Text swap left a prompt unchanged")
        _, books, stop = loss(model, x, y)
        _, other, _ = loss(model, swapped, y)
        totals += torch.cat((books, stop[None])).cpu().double() * len(keys)
        wrong += float(other[0]) * len(keys)
    totals /= len(names)
    return dict(
        validation_loss=float(totals[:8].mean()),
        books=totals[:8].tolist(),
        stop_loss=float(totals[8]),
        swap_gap=wrong / len(names) - float(totals[0]),
    )


@torch.inference_mode()
def run(dest, seed):
    assert LR_DECAY and BATCH == 8
    torch.set_num_threads(2)
    items, s, v, _ = data()
    info = read(SOURCE / "info.json")
    probes = read(SOURCE / "validation-preview.json")
    train = [m["name"] for m in info["clips"]]
    assert (
        len(train) == len(probes) == 5
        and set(train) <= set(s["train"])
        and set(probes) <= set(s["validation"])
    )
    ck = SOURCE / "latest.pt"
    sha = digest(ck)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    assert state["epoch"] == 80 and state["identity"] == info["identity"] and state["vocab"] == v
    assert state["identity"]["dataset_hash"] == digest(OUT / "phones.jsonl") + digest(OUT / "targets.npz")
    net = SamplingPositionModel(len(v)).eval()
    net.load_state_dict(state["model"])
    dest.mkdir(parents=True)
    labels = read(OUT / "display.json")
    save(
        dest / "config.json",
        dict(
            checkpoint_sha256=sha,
            epoch=80,
            seed=seed,
            top_k=50,
            temperature=0.8,
            detail="greedy",
            training=len(s["train"]),
            validation=len(s["validation"]),
            train=train,
            probes=probes,
            labels={k: labels[k] for k in train + probes},
        ),
    )
    log = []
    for part, keys, archive, offset in [("validation", probes, "val", 0), ("train", train, "pred", 1)]:
        x, _ = batch(items, keys, "cpu")
        for mode, temp in [("greedy", 0.0), ("sampling", 0.8)]:
            y, a, caps = net.generate(
                x, temperature=temp, generator=torch.Generator().manual_seed(seed + offset)
            )
            codes = {k: t[t[:, 0] >= 0].numpy().astype("int16") for k, t in zip(keys, y, strict=True)}
            if mode == "greedy":
                with np.load(SOURCE / f"{archive}-30.npz") as original:
                    for k in keys:
                        np.testing.assert_array_equal(codes[k], original[k])
            for i, k in enumerate(keys):
                log.append(metrics(k, part, mode, codes[k], items[k][1], caps[i]))
            np.savez_compressed(
                dest / f"{part}-{mode}-heads.npz",
                **{k: a[i, :, : len(codes[k]), : len(items[k][0])].numpy() for i, k in enumerate(keys)},
            )
            tmp = dest / "codes.tmp.npz"
            np.savez_compressed(tmp, **codes)
            tmp.replace(dest / f"{part}-{mode}.npz")
            print("verified", part, mode, flush=True)
    write_csv(dest / "previews.csv", log)
    scores = evaluate(net, items, s["validation"])
    save(dest / "loss.json", scores)
    print(scores, flush=True)
    rows = []
    for mode, temp in [("greedy", 0.0), ("sampling", 0.8)]:
        rng = torch.Generator().manual_seed(seed + 2)
        all_codes = {}
        for group in groups(s["validation"]):
            x, _ = batch(items, group, "cpu")
            y, _, caps = net.generate(x, temperature=temp, generator=rng)
            for key, t, cap in zip(group, y, caps, strict=True):
                arr = t[t[:, 0] >= 0].numpy().astype("int16")
                all_codes[key] = arr
                rows.append(metrics(key, "validation", mode, arr, items[key][1], cap))
            save(dest / "progress.json", dict(mode=mode, completed=len(all_codes), total=56))
        np.savez_compressed(dest / f"all-{mode}.npz", **all_codes)
        print(mode, len(all_codes), flush=True)
    assert sha == digest(ck)
    write_csv(dest / "validation.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(args.out, args.seed)
