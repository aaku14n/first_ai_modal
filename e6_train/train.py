"""Cloud E6 continuation core. Only a signed-off, frozen release can be loaded."""

import json
import os
from pathlib import Path

from e6_prep.conditioning import batch, build_model, mapping
from e6_prep.padding import padded_config
from e6_prep.plan import CONFIG, read, save, sentence
from e6_prep.release import check_readiness

from . import plan


def load_delivery(folder, legacy, speakers, reserved):
    import numpy as np

    from e5_prep.storage import sha

    folder = Path(folder)
    report = read(folder / "report.json")
    rows = [json.loads(s) for s in (folder / "clips.jsonl").read_text().splitlines()]
    splits = read(folder / "splits.json")
    accepted = check_readiness(rows, report, splits, padded_config(read(CONFIG), report))
    ids = mapping(speakers)
    if len(reserved) != 20 or {r["clip_id"] for r in reserved} != set(legacy.split["test"]):
        raise ValueError("Wrong reserved split")
    protected = list(legacy.rows.values()) + reserved
    texts = {sentence(r["text_original"]) for r in protected}
    audio = {r["audio_sha256"] for r in protected}
    known = {r["clip_id"] for r in protected}
    result = {}
    with np.load(folder / "codes8.npz", allow_pickle=False) as z:
        for r in rows:
            if r["split"] == "excluded":
                continue
            sig = sentence(r["text_norm"])
            k = r["clip_id"]
            if k in known or sig in texts or r["audio_sha256"] in audio:
                raise ValueError("Duplicate or held-out overlap")
            known.add(k)
            texts.add(sig)
            audio.add(r["audio_sha256"])
            if r["split"] not in ("train", "validation"):
                continue
            arr = z[k]
            if (
                arr.dtype.kind not in "iu"
                or arr.shape != ((round(24000 * r["duration_s"]) + 1919) // 1920, 8)
                or not 0 <= arr.min() <= arr.max() < 2048
                or sha(arr.astype("<i2").tobytes()) != r["code_sha256"]
            ):
                raise ValueError("Delivery code mismatch")
            if ids[r["speaker_id"]] == 0:
                raise ValueError("Protected speaker")
            r = dict(r, sentence_type="unknown")
            result[k] = (r, arr)
    new = [r["clip_id"] for r in accepted]
    if not new or {result[k][0]["speaker_id"] for k in new if ids[result[k][0]["speaker_id"]] != 10} - {
        result[k][0]["speaker_id"] for k in splits["validation"]
    }:
        raise ValueError("Missing speaker validation")
    return ids, result, new


def run(parent, old, delivery, speakers, reserved, output, assess, backup):
    """assess returns detailed speech panels and backup verifies each checkpoint on remote storage."""
    import torch

    from flat_rasa.depth_model import weighted_code_loss
    from flat_rasa.e4_device import initialize, precision
    from flat_rasa.e5_data import Dataset
    from flat_rasa.e5_plan import ARMS, MODEL, TRAIN
    from flat_rasa.model import SEED
    from flat_rasa.train_e5 import evaluate, load_checkpoint

    if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
        raise RuntimeError("Cloud A40 required")
    if not callable(assess) or not callable(backup):
        raise ValueError("Speech and backups required")
    plan.verify_parent(parent)
    initialize(SEED)
    os.umask(0o077)
    legacy = Dataset(old, "cpu", "e5-main")
    if legacy.audit["files"]["source.json"] != plan.SOURCE_HASH:
        raise ValueError("Parent data mismatch")
    state = load_checkpoint(parent)
    if state["arm"] != "e5-main" or state["epoch"] != 30 or state["vocab"] != legacy.vocab:
        raise ValueError("Wrong checkpoint")
    keys = read(Path(old) / "panel-ids.json")
    if keys != state["info"]["speech_keys"][:15]:
        raise ValueError("Frozen panel mismatch")
    ids, examples, new = load_delivery(delivery, legacy, speakers, reserved)
    model = build_model(legacy.vocab, ids, 320)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.first_temperature = 0.6
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Optimizer moments and training counters start at zero.
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan.PEAK, weight_decay=TRAIN["weight_decay"])
    old_keys = legacy.names["train"]
    steps = plan.steps_per_round(len(old_keys), len(new))
    weights = torch.tensor(ARMS["e5-main"]["weights"], device="cuda")
    history = []
    step = 0
    info = dict(
        parent=plan.PARENT_HASH,
        speaker_map=ids,
        books=8,
        width=320,
        depth=4,
        rounds=plan.ROUNDS,
        updates_per_round=steps,
        delivery=plan.digest(Path(delivery) / "clips.jsonl"),
        schedule=dict(warmup=plan.WARMUP, peak=plan.PEAK, hold=plan.HOLD, final=plan.FINAL),
    )
    save(output / "info.json", info)
    for epoch in range(1, plan.ROUNDS + 1):
        model.train()
        for group in plan.batches(old_keys, new, epoch):
            step += 1
            lr = plan.rate(step, steps)
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            items = [examples[k] if k in examples else (legacy.rows[k], legacy.items[k][1]) for k in group]
            x, y, g, condition = batch(items, ids, legacy.vocab, True)
            with precision(y.device):
                logits, stop = model(x, y, **condition)
            objective, _, _ = weighted_code_loss(logits.float(), stop.float(), y, weights)
            objective = objective + MODEL["position_weight"] * model.alignment_loss(g.float())
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip_norm"], error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 10 == 0:
                save(
                    output / "status.json",
                    dict(epoch=epoch, update=step, lr=lr, loss=float(objective.detach())),
                )
            del logits, objective, stop
        # Evaluate loss on GPU batches while keeping it out of the checkpoint ranking.
        with torch.inference_mode():
            for k in legacy.names["validation"]:
                x, y = legacy.items[k]
                legacy.items[k] = (x.cuda(), y.cuda())
            legacy.device = "cuda"
            val = evaluate(model, legacy)
        checkpoint = output / f"round-{epoch:02d}.pt"
        temp = output / "writing.pt"
        torch.save(
            dict(
                model=model.state_dict(),
                epoch=epoch,
                info=info,
                optimizer=optimizer.state_dict(),
                step=step,
                vocab=legacy.vocab,
                arm="e6",
                validation=val,
                history=history,
            ),
            temp,
        )
        temp.replace(checkpoint)
        checksum = plan.digest(checkpoint)
        if backup(checkpoint) != checksum:
            raise ValueError("Unverified checkpoint")
        if epoch == plan.HOLD:
            save(output / "pre-decay.json", dict(file=checkpoint.name, sha256=checksum))
        if epoch % plan.SCORE_EVERY:
            continue
        # A missing or partial panel is an evaluation failure, never an early-stop vote.
        with torch.inference_mode():
            measured = assess(model.eval(), legacy, examples, ids, keys, epoch)
        result = plan.panel(measured["syspin"], keys)
        result.update(epoch=epoch, sha256=checksum)
        history.append(result)
        best, stale, done = plan.selection(history)
        save(output / f"speech-{epoch:02d}.json", measured)
        save(output / "selection.json", dict(best=best, stale=stale, panels=history))
        if done:
            return best
