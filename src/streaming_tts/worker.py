"""Bounded local/GPU worker; never allocates cloud compute or modifies Studio."""

import argparse
import json
import random
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .codec import MimiCodec, stage_codec
from .data import digest, fetch_audio, load_manifest
from .model import FrameGenerator, ModelConfig

PUBLISH_PREFIX = None
PUBLISH_CLIENT = None
LAST_EVENT_PUBLISH = {}
PROGRESS_PUBLISHER = None


def enable_background_progress():
    """Keep cloud progress transfer off the optimizer thread; checkpoints remain verified synchronously."""
    global PROGRESS_PUBLISHER
    if PROGRESS_PUBLISHER is None:
        from .background_io import ProgressPublisher
        PROGRESS_PUBLISHER = ProgressPublisher(publish)
    return PROGRESS_PUBLISHER



def publish(path: Path, root: Path):
    """Publish only worker-owned outputs to a run-specific cloud prefix."""
    if not PUBLISH_PREFIX:
        return
    from google.cloud import storage

    bucket, prefix = PUBLISH_PREFIX[5:].split("/", 1)
    name = prefix.rstrip("/") + "/" + path.relative_to(root).as_posix()
    global PUBLISH_CLIENT
    if PUBLISH_CLIENT is None:
        PUBLISH_CLIENT = storage.Client()
    client = PUBLISH_CLIENT
    blob = client.bucket(bucket).blob(name)
    blob.upload_from_filename(str(path), timeout=120, checksum="crc32c")
    if path.suffix == ".pt":
        import base64

        import google_crc32c

        blob.reload(timeout=20)
        expected = base64.b64encode(google_crc32c.value(path.read_bytes()).to_bytes(4, "big")).decode()
        if blob.crc32c != expected or blob.size != path.stat().st_size:
            raise ValueError("Cloud checkpoint integrity check failed")
        receipt = {
            "sha256": digest(path),
            "crc32c": expected,
            "generation": int(blob.generation),
            "bytes": path.stat().st_size,
        }
        client.bucket(bucket).blob(name + ".receipt.json").upload_from_string(
            json.dumps(receipt), content_type="application/json", timeout=20
        )


def event(directory: Path, name: str, **fields):
    directory.mkdir(parents=True, exist_ok=True)
    value = {"time": datetime.now(UTC).isoformat(), "event": name, **fields}
    with (directory / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    now = time.monotonic()
    if name not in ("tokenized", "update") or now - LAST_EVENT_PUBLISH.get(directory, 0) >= 5:
        if PROGRESS_PUBLISHER is not None:
            PROGRESS_PUBLISHER.submit(directory / "events.jsonl", directory)
        else:
            publish(directory / "events.jsonl", directory)
        LAST_EVENT_PUBLISH[directory] = now
    print(json.dumps(value, ensure_ascii=False), flush=True)


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(path)


def cache_tokens(args):
    rows = load_manifest(args.manifest)
    config = json.loads(args.config.read_text())
    cfg = ModelConfig(**config["model"])
    by_id = {r["clip_id"]: r for r in rows}
    # Bounded pilot selection covers both training and validation before expanding.
    ordered = sorted(
        (r for r in rows if r["split"] != "test"),
        key=lambda r: (r["split"] != "validation", r["clip_id"]),
    )
    if args.limit:
        validation = [r for r in ordered if r["split"] == "validation"][: max(2, args.limit // 5)]
        train = [r for r in ordered if r["split"] == "train"][: args.limit - len(validation)]
        ordered = validation + train
    selected = {r["clip_id"] for r in ordered}
    selected |= {by_id[c]["reference_clip_id"] for c in list(selected)}
    pending = list(selected)
    while pending:
        row = by_id[pending.pop()]
        refs = row.get("reference_candidates", [row["reference_clip_id"]]) if config["training"].get("randomize_references", False) else [row["reference_clip_id"]]
        for ref in refs:
            if ref not in selected:
                selected.add(ref)
                pending.append(ref)
    args.output.mkdir(parents=True, exist_ok=True)
    codec = MimiCodec(args.codec, args.device, cfg.codebooks)
    identity = {
        "manifest_sha256": digest(args.manifest),
        "codec": codec.identity,
        "encoding": "offline_causal_v2",
    }
    receipt = args.output / "identity.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError("Token cache belongs to a different dataset/codec")
    atomic_json(receipt, identity)
    deadline = time.monotonic() + args.max_seconds
    completed = 0
    processed_seconds = 0
    from google.cloud import storage

    download_client = (
        storage.Client() if any(by_id[c]["audio_uri"].startswith("gs://") for c in selected) else None
    )
    pool = ThreadPoolExecutor(max_workers=8)
    futures = {
        cid: pool.submit(fetch_audio, by_id[cid], args.output / "audio", download_client)
        for cid in sorted(selected)
        if not (args.output / f"{by_id[cid]['audio_sha256']}.pt").exists()
    }
    for cid in sorted(selected):
        if time.monotonic() >= deadline or (args.output / "STOP").exists():
            event(args.output, "tokenization_stopped", completed=completed, planned=len(selected))
            pool.shutdown(wait=False, cancel_futures=True)
            return
        row = by_id[cid]
        key = row["audio_sha256"]
        dest = args.output / f"{key}.pt"
        if not dest.exists():
            audio = futures[cid].result()
            codes, samples = codec.encode(audio, whole_clip=True)
            if len(codes) > cfg.max_audio_frames:
                raise ValueError("Audio exceeds frame limit; revise manifest instead of truncating text")
            tmp = dest.with_suffix(".partial")
            torch.save({"codes": codes, "samples": samples, "audio_sha256": key}, tmp)
            tmp.replace(dest)
        completed += 1
        processed_seconds += row["end_seconds"] - row["start_seconds"]
        event(
            args.output,
            "tokenized",
            completed=completed,
            planned=len(selected),
            processed_audio_seconds=processed_seconds,
        )
    pool.shutdown(wait=True)
    subset = [r for r in rows if r["clip_id"] in selected]
    (args.output / "selected.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset)
    )
    if PUBLISH_PREFIX:
        archive_path = args.output / "tokens.tar.gz"
        with tarfile.open(archive_path, "w:gz", compresslevel=1) as archive:
            for file in sorted(args.output.glob("*.pt")):
                archive.add(file, arcname=file.name)
            for name in ("identity.json", "selected.jsonl"):
                archive.add(args.output / name, arcname=name)
        publish(archive_path, args.output)
        atomic_json(
            args.output / "tokens-receipt.json",
            {"sha256": digest(archive_path), "bytes": archive_path.stat().st_size},
        )
        publish(args.output / "tokens-receipt.json", args.output)
    event(args.output, "tokens_ready", clips=len(subset), identity=identity)


def read_codes(row, cache: Path):
    data = torch.load(cache / f"{row['audio_sha256']}.pt", map_location="cpu", weights_only=True)
    if data["audio_sha256"] != row["audio_sha256"]:
        raise ValueError("Cached audio binding mismatch")
    return data["codes"].long()


def save_checkpoint(path, model, optimizer, update, binding, elapsed, training_state=None):
    temp = path.with_suffix(".partial")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(model.cfg),
            "update": update,
            "binding": binding,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "elapsed_seconds": elapsed,
            "training_state": training_state,
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        temp,
    )
    temp.replace(path)


def render_samples(
    model,
    codec,
    reference,
    prompts,
    output,
    max_frames,
    temperature,
    deadline=float("inf"),
    training_reference=None,
):
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for index, text in enumerate(prompts):
        if time.monotonic() >= deadline:
            break
        start = time.perf_counter()
        first = None
        arrivals = []
        chunks = []
        chosen_reference = training_reference if index == 0 and training_reference is not None else reference
        from .evaluation import repetition_stats
        generation = {}; generated_codes = []
        def measured_frames():
            iterator = model.frames(text, chosen_reference, max_frames, temperature, metadata=generation)
            try:
                for frame in iterator:
                    generated_codes.append(frame.detach().cpu().tolist())
                    yield frame
            finally:
                iterator.close()
        decoded = codec.decode_frames(measured_frames())
        for audio in decoded:
            now = time.perf_counter() - start
            first = now if first is None else first
            arrivals.append({"seconds": now, "samples": len(audio)})
            chunks.append(audio)
            if time.monotonic() >= deadline:
                break
        decoded.close()
        elapsed = time.perf_counter() - start
        path = output / f"sample-{index + 1}.wav"
        if chunks:
            sf.write(path, np.concatenate(chunks), codec.sample_rate, subtype="PCM_16")
        rms = float(np.sqrt(np.mean(np.concatenate(chunks).astype(np.float64) ** 2))) if chunks else 0.0
        results.append(
            {
                "text": text,
                "file": path.name if chunks else None,
                "server_first_pcm_seconds": first,
                "server_finish_seconds": elapsed,
                "audio_seconds": sum(len(x) for x in chunks) / codec.sample_rate,
                "frames": len(chunks),
                "stop_reason": generation.get("stop_reason", "incomplete"),
                "eos": generation.get("stop_reason") == "eos",
                **repetition_stats(generated_codes),
                "hit_frame_limit": len(chunks) >= max_frames,
                "arrivals": arrivals,
                "intelligibility": "not_evaluated",
                "text_category": "training_sentence" if index == 0 else "unseen_sentence",
                "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
                "quality_warning": "Near-silent output; failed audibility check"
                if rms < 0.001
                else "Listening required; intelligibility not verified",
                "measurement": "server generation/decode; excludes transport/client playback",
            }
        )
    atomic_json(output / "samples.json", results)
    import html

    cards = []
    for item in results:
        audio_tag = f'<audio controls src="{item["file"]}"></audio>' if item["file"] else "No audio generated"
        cards.append(f"<p>{html.escape(item['text'])}</p>{audio_tag}")
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Checkpoint samples</title>'
        "<h1>Checkpoint samples</h1><p>Experimental synthetic speech. "
        "Generated PCM does not imply intelligible speech.</p>" + "".join(cards)
    )
    return results


def train(args):
    config = json.loads(args.config.read_text())
    cfg = ModelConfig(**config["model"])
    tc = config["training"]
    rows = load_manifest(args.manifest)
    by_id = {r["clip_id"]: r for r in rows}
    training = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    if not validation:
        raise ValueError("Validation clips required")
    if not 1 <= tc["max_updates"] <= 10000 or not 1 <= tc["max_seconds"] <= 7200:
        raise ValueError("Set explicit bounded training limits")
    cache_identity = json.loads((args.cache / "identity.json").read_text())
    codec = MimiCodec(args.codec, args.device, cfg.codebooks)
    if cache_identity["codec"] != codec.identity:
        raise ValueError("Cached token codec differs from decoder")
    binding = {"manifest_sha256": digest(args.manifest), "codec": codec.identity}
    codes = {cid: read_codes(r, args.cache) for cid, r in by_id.items()}
    random.seed(tc["seed"])
    torch.manual_seed(tc["seed"])
    model = FrameGenerator(cfg).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    from .training_control import learning_rate, CheckpointTracker
    tracker=CheckpointTracker(args.output/"checkpoint-selection.json", **tc.get("early_stop", {}))
    start_update = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if asdict(ModelConfig(**state["config"])) != asdict(cfg) or state["binding"] != binding:
            raise ValueError("Resume architecture/dataset/codec binding differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = tc["learning_rate"]
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        start_update = state["update"]
    elif getattr(args, "warm_start", None):
        state = torch.load(args.warm_start, map_location="cpu", weights_only=True)
        if asdict(ModelConfig(**state["config"])) != asdict(cfg) or state["binding"]["codec"] != binding["codec"]:
            raise ValueError("Warm-start architecture/codec differs")
        model.load_state_dict(state["model"])
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "latest.pt").exists() and not args.resume:
        raise ValueError("Existing run: use resume or a new output directory")
    atomic_json(
        args.output / "run-config.json", {"config": config, "binding": binding, "model": model.description()}
    )
    event(
        args.output,
        "training_ready",
        **model.description(),
        train_clips=len(training),
        validation_clips=len(validation),
        device=args.device,
    )
    began = time.monotonic()
    deadline = began + tc["max_seconds"]
    update = start_update
    # Reconstruct the shuffled coverage cursor when resuming old checkpoints that
    # saved RNG but not the unconsumed permutation. Every update has fixed accumulation.
    seen = set()
    presentations = start_update * tc["gradient_accumulation"]
    order = []
    cursor_rng = random.Random(tc["seed"])
    for _ in range(presentations):
        if not order:
            order = list(training)
            cursor_rng.shuffle(order)
        seen.add(order.pop()["clip_id"])
    event(
        args.output,
        "training_limits",
        max_updates=tc["max_updates"],
        max_seconds=tc["max_seconds"],
        start_update=start_update,
        planned_train_clips=len(training),
    )
    for update in range(start_update + 1, tc["max_updates"] + 1):
        if time.monotonic() >= deadline or (args.output / "STOP").exists():
            update -= 1
            break
        model.train()
        for pg in optimizer.param_groups: pg["lr"]=learning_rate(tc["learning_rate"],update,tc.get("lr_schedule"))
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(tc["gradient_accumulation"]):
            if not order:
                order = list(training)
                random.shuffle(order)
            row = order.pop()
            seen.add(row["clip_id"])
            presentations += 1
            from .data import select_reference
            ref_id = select_reference(row, by_id, randomized=tc.get("randomize_references", False))
            loss = model.loss(row["text"], codes[ref_id], codes[row["clip_id"]])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            (loss / tc["gradient_accumulation"]).backward()
            total_loss += loss.item() / tc["gradient_accumulation"]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        event(
            args.output,
            "update",
            update=update,
            loss=total_loss,
            elapsed_seconds=time.monotonic() - began,
            unique_training_clips=len(seen),
            training_presentations=presentations,
            max_updates=tc["max_updates"],
            budget_remaining_seconds=max(0, deadline - time.monotonic()),
            gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
            gpu_reserved_bytes=torch.cuda.memory_reserved() if args.device == "cuda" else None,
        )
        if update % tc["checkpoint_every"] == 0 or update == tc["max_updates"]:
            checkpoint = args.output / f"update-{update}.pt"
            save_checkpoint(checkpoint, model, optimizer, update, binding, time.monotonic() - began)
            publish(checkpoint, args.output)
            model.eval()
            values = []
            with torch.inference_mode():
                for row in validation[: tc["validation_examples"]]:
                    if time.monotonic() >= deadline:
                        break
                    values.append(
                        model.loss(row["text"], codes[row["reference_clip_id"]], codes[row["clip_id"]]).item()
                    )
            event(
                args.output,
                "checkpoint_saved",
                update=update,
                file=checkpoint.name,
                validation_loss=float(np.mean(values)) if values else None,
            )
            stop_decision=tracker.validation(update,total_loss,float(np.mean(values)),checkpoint.name) if values else {"stop":False}
            # Leave room for interactive sampling; deadline also checked between samples.
            if time.monotonic() < deadline:
                row = validation[0]
                samples = render_samples(
                    model,
                    codec,
                    codes[row["reference_clip_id"]],
                    [training[0]["text"], *config["evaluation"]["prompts"]],
                    args.output / f"samples-{update}",
                    tc["sample_frames"],
                    config["evaluation"]["temperature"],
                    deadline,
                    training_reference=codes[training[0]["reference_clip_id"]],
                )
                for path in (args.output / f"samples-{update}").iterdir():
                    publish(path, args.output)
                event(
                    args.output,
                    "samples_ready",
                    update=update,
                    files=[s["file"] for s in samples],
                    sample_directory=f"samples-{update}",
                )
            if stop_decision["stop"]: break
    save_checkpoint(args.output / "latest.pt", model, optimizer, update, binding, time.monotonic() - began)
    publish(args.output / "latest.pt", args.output)
    event(
        args.output,
        "training_stopped",
        update=update,
        reason="budget_stop_or_update_limit",
        elapsed_seconds=time.monotonic() - began,
        gpu_release="provider allocation is external; worker does not allocate or delete pods",
    )


def main():
    global PUBLISH_PREFIX
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    stage = sub.add_parser("stage-codec")
    stage.add_argument("--output", type=Path, required=True)
    for name in ("cache", "train"):
        command = sub.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--codec", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
        command.add_argument("--publish-prefix")
        if name == "cache":
            command.add_argument("--limit", type=int, default=32)
            command.add_argument("--max-seconds", type=int, default=600)
        else:
            command.add_argument("--cache", type=Path, required=True)
            command.add_argument("--resume", type=Path)
            command.add_argument("--warm-start", type=Path)
    args = parser.parse_args()
    PUBLISH_PREFIX = getattr(args, "publish_prefix", None)
    if PUBLISH_PREFIX and (not PUBLISH_PREFIX.startswith("gs://") or "/runs/" not in PUBLISH_PREFIX):
        raise ValueError("Publish prefix must be a dedicated gs://.../runs/<run-name> path")
    if args.command == "stage-codec":
        print(json.dumps(stage_codec(args.output)))
    elif args.command == "cache":
        cache_tokens(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
