"""Consume approved decisions from the controller. No ASR or training."""

import base64, hashlib, io, json, os, sys, time, traceback, unicodedata, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from .batch_cloud import bundle, clear, enc, seal, sha, transfer
from .rules import Hold, punctuate
from flat_rasa.e5_punct import parse


def aligner(cfg):
    from .cloud import resource, install
    from e4_cloud.store import unpack

    if cfg.get("timing_replacement"):
        if sha(Path("assets/aligner.pt").read_bytes()) != cfg["timing_replacement"]:
            raise ValueError("aligner drift")
        install(["soundfile", "pillow", "pytest", "espeakng-loader==0.2.4"], "deps")
    else:
        with ThreadPoolExecutor(1) as pool:
            download = pool.submit(resource, cfg["models"], Path("models.enc"), cfg["digest"])
            install(
                [
                    "soundfile",
                    "moshi==0.2.13",
                    "huggingface-hub==0.36.0",
                    "transformers==4.54.1",
                    "pillow",
                    "pytest",
                    "numpy<2.3",
                    "espeakng-loader==0.2.4",
                ],
                "deps",
            )
            download.result()
        unpack(Path("models.enc"), Path("."), "models", base64.b64decode(os.environ.pop("E6_MODEL_KEY")))
    import torch
    from .engine import Engine
    from flat_rasa.e4_starts import net_for

    if not torch.cuda.is_available() or "A40" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected A40")
    torch.set_num_threads(3)
    state = torch.load("assets/aligner.pt", map_location="cpu", weights_only=True)
    obj = Engine.__new__(Engine)
    obj.net = net_for(state).cuda()
    obj.inventory = state["inventory"]
    obj.median = cfg["median"]
    if cfg.get("timing_replacement"):
        return obj
    from streaming_tts.codec import MimiCodec

    obj.codec = MimiCodec(Path("assets/receipt.json"), device="cuda", codebooks=8)
    if obj.codec.identity != cfg["codec"]:
        raise ValueError("codec identity mismatch")
    return obj


def batch_inputs(group, limit=8, max_frames=1536):
    """Bucket similar lengths to minimize padding while bounding memory."""
    chunk = []
    for d in sorted(group, key=lambda item: item["samples"]):
        frames = (d["samples"] + 1919) // 1920
        if chunk and (len(chunk) >= limit or frames * (len(chunk) + 1) > max_frames):
            yield chunk
            chunk = []
        chunk.append(d)
    if chunk:
        yield chunk


def parallel_codes(engine, z, group):
    """Use only bit-identical results. Unmatched or unsupported items fall back to single-clip encoding."""
    import numpy as np
    import soundfile as sf
    import torch

    out = {}
    if not getattr(engine, "codec", None):
        return out
    for chunk in batch_inputs(group):
        if len(chunk) < 2:
            continue
        total = (chunk[-1]["samples"] + 1919) // 1920
        pcm = np.zeros((len(chunk), 1, total * 1920), dtype="float32")
        for j, d in enumerate(chunk):
            data = z.read("audio/" + d["id"] + ".flac")
            y, sr = sf.read(io.BytesIO(data), dtype="float32")
            if sha(data) != d["audio"] or sr != 24000 or y.shape != (d["samples"],):
                raise ValueError("Invalid batch input")
            pcm[j, 0, : len(y)] = y
        try:
            with torch.inference_mode():
                raw = engine.codec.model.encode(torch.from_numpy(pcm).to("cuda")).cpu()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if tuple(raw.shape) != (len(chunk), 8, total):
            continue
        for j, d in enumerate(chunk):
            frames = (d["samples"] + 1919) // 1920
            a = raw[j, :, :frames].T.contiguous().numpy().astype("<i2")
            if sha(a.tobytes()) == d["codes"]:
                out[d["id"]] = a
    return out


def prepare(engine, cfg, d, row, a, c, precomputed=None):
    import soundfile as sf
    from flat_rasa.e5_gaps import guidance
    from streaming_tts.syspin_frontend import runtime

    r = dict(row)
    if (
        r["source_sha256"] != d["source"]
        or sha(a) != d["audio"]
        or r["speaker"] != d["label"]
        or r["text"] != d["supplied"]
        or r["clip_id"] != d["id"]
        or r["split"] != "train"
        or not r["cleared"]
        or not r.get("license_ref")
        or r["source_id"] != d["source_id"]
    ):
        raise ValueError("source drift")
    decision = d["review"]
    if decision["decision"] not in ("approve", "whisper") or sha(enc(decision)) != d["decision"]:
        raise ValueError("invalid review")
    r.update(
        original_flags=d["flags"],
        flags=[],
        human_review=decision,
        supplied_text=d["supplied"],
        text=decision["selected_text"],
        text_source="human_corrected",
        original_transcript_status=r.get("transcript_status"),
        transcript_status="pass",
    )
    y, sr = sf.read(io.BytesIO(a), dtype="float32")
    if sr != 24000 or y.ndim != 1 or len(y) != d["samples"]:
        raise ValueError("audio mismatch")
    import numpy as np

    old = np.load(io.BytesIO(c), allow_pickle=False)
    if sha(old.astype("<i2").tobytes()) != d["codes"]:
        raise Hold("stored_codes")
    if precomputed is not None:
        if sha(precomputed.tobytes()) != d["codes"]:
            raise Hold("wrong_batch_result")
        arr, length = precomputed, len(y)
    elif cfg.get("timing_replacement"):
        if d.get("regeneration_receipt") != d["codes"]:
            raise Hold("missing_regeneration")
        arr = old.astype("<i2")
        length = len(y)
    else:
        path = Path("input.flac")
        path.write_bytes(a)
        codes, length = engine.codec.encode(path, whole_clip=True)
        arr = codes.numpy().astype("<i2")
    if length != len(y) or arr.shape != ((length + 1919) // 1920, 8) or arr.min() < 0 or arr.max() >= 2048:
        raise Hold("codec_output")
    d["regenerated"] = sha(arr.tobytes())
    r["previous_code_sha256"] = r.get("code_sha256")
    r["code_sha256"] = d["regenerated"]
    stream = io.BytesIO()
    np.save(stream, arr, allow_pickle=False)
    c = stream.getvalue()
    words, _, _ = parse(unicodedata.normalize("NFC", r["text"]))
    try:
        phones = [unicodedata.normalize("NFD", x) for x in runtime(" ".join(words))]
    except ValueError as error:
        raise Hold("word_normalization") from error
    if not phones or any(cfg["vocab"].get(x, 81) > 80 for x in phones):
        raise Hold("phonemes")
    r.update(phonemes=phones, g2p_version="syspin-runtime-espeakng-0.2.4")
    r.pop("timing_hold", None)
    if len(engine.align(r, y, Path("review.wav"))) != len(y):
        raise Hold("audio_edit_required")
    if r["flags"]:
        raise Hold("|".join(r["flags"]))
    r.update(punctuate(r, cfg["vocab"], cfg["punctuation"]))
    if len(guidance(r)) != (d["samples"] + 1919) // 1920:
        raise Hold("timing_coverage")
    r.update(
        reprocessed=True, alignment_text_sha256=sha(r["text"].encode()), alignment_audio_sha256=d["audio"]
    )
    if d.get("independent"):
        raise Hold("independent_audio")
    return bundle(r, dict(d, codes=d["regenerated"]), a, c)


def worker(cfg):
    key = AESGCM(base64.b64decode(cfg["key"]))
    inp = AESGCM(base64.b64decode(os.environ.pop("INPUT_KEY")))
    out = AESGCM(base64.b64decode(os.environ.pop("OUTPUT_KEY")))
    done = {}

    def report(phase, **extra):
        transfer(
            cfg["status"],
            seal(key, "status", enc(dict(phase=phase, time=time.time(), results=done, **extra))),
        )

    def archive(n):
        ref = cfg["sections"][n]
        path = Path(n + ".zip")
        if not path.exists():
            b = clear(inp, n, transfer(ref["url"]))
            if sha(b) != ref["sha"]:
                raise ValueError("archive mismatch")
            path.write_bytes(b)
        return path

    def send(d, buf):
        if d.get("existing"):
            b = transfer(d["read"])
            prev = clear(out, d["name"], b)
            if sha(prev) != d["existing"]["sha256"]:
                raise ValueError("previous bundle drift")
            with zipfile.ZipFile(io.BytesIO(prev)) as orig, zipfile.ZipFile(io.BytesIO(buf)) as fresh:
                a = json.loads(orig.read("transcript.json"))
                z = json.loads(fresh.read("transcript.json"))
                keys = (
                    "clip_id",
                    "text",
                    "text_punct",
                    "phonemes",
                    "phone_ids",
                    "ctc_ends_samples",
                    "gaps",
                    "audio_sha256",
                    "code_sha256",
                    "training_slot",
                )
                if any(a.get(k) != z.get(k) for k in keys) or orig.read("recording.flac") != fresh.read(
                    "recording.flac"
                ):
                    return {"hold": "prior_alignment_differs"}
            return dict(sha256=sha(prev), size=len(b), md5=base64.b64encode(hashlib.md5(b).digest()).decode())
        transfer(d["put"], seal(out, d["name"], buf), True)
        b = transfer(d["read"])
        if clear(out, d["name"], b) != buf:
            raise ValueError("readback mismatch")
        return dict(sha256=sha(buf), size=len(b), md5=base64.b64encode(hashlib.md5(b).digest()).decode())

    try:
        report("loading aligner")
        engine = aligner(cfg)
        report("aligner ready")
        last = time.monotonic()
        with ThreadPoolExecutor(6) as pool:
            while True:
                try:
                    msg = json.loads(clear(key, "queue", transfer(cfg["queue"])))
                except Exception as exc:
                    if (
                        getattr(getattr(exc, "response", None), "status_code", None) == 404
                        and time.monotonic() - last < 150
                    ):
                        time.sleep(3)
                        continue
                    raise
                if time.time() > msg["expires"]:
                    break
                waiting = [d for k, d in msg["rows"].items() if k not in done]
                if not waiting:
                    if msg["close"] or time.monotonic() - last > 90:
                        break
                    time.sleep(2)
                    continue
                groups = {}
                for d in waiting:
                    groups.setdefault(d["section"], []).append(d)
                jobs = {n: pool.submit(archive, n) for n in groups}
                for n, group in groups.items():
                    uploads = {}
                    with zipfile.ZipFile(jobs[n].result()) as z:
                        records = {x["clip_id"]: x for x in json.loads(z.read("pending.json"))}
                        codes = parallel_codes(engine, z, group)
                        for d in group:
                            k = d["id"]
                            try:
                                buf = prepare(
                                    engine,
                                    cfg,
                                    d,
                                    records[k],
                                    z.read("audio/" + k + ".flac"),
                                    z.read("codes/" + k + ".npy"),
                                    codes.get(k),
                                )
                            except Hold as e:
                                done[k] = {"hold": str(e)}
                            except (ValueError, AssertionError, KeyError) as e:
                                done[k] = {
                                    "hold": "check_"
                                    + type(e).__name__
                                    + "_"
                                    + str(traceback.extract_tb(e.__traceback__)[-1].lineno)
                                }
                            else:
                                uploads[k] = pool.submit(send, d, buf)
                    for k, f in uploads.items():
                        done[k] = f.result()
                    for d in group:
                        obj = done[d["id"]]
                        if "regenerated" in d:
                            obj["regenerated"] = d["regenerated"]
                        if d.get("independent"):
                            obj["independent"] = d["independent"]
                    report("processing")
                    last = time.monotonic()
        report("complete")
    except Exception as e:
        report(
            "failed",
            error=type(e).__name__,
            lines=[(Path(x.filename).name, x.lineno) for x in traceback.extract_tb(e.__traceback__)][-5:],
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    worker(json.load(sys.stdin))
