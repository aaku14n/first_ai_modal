"""CUDA-only preparation, width selection, memorization and inference probes."""

import base64
import csv
import io
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import torch
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from e4_cloud.store import digest, unpack
from flat_rasa.e4_device import initialize
from flat_rasa.e5_audible import check as audible
from flat_rasa.e5_audible import idle
from flat_rasa.e5_data import ROOT, read
from flat_rasa.e5_latency import memorize, prepare, trial
from flat_rasa.e5_levels import normalize, sha
from flat_rasa.e5_reference import decode
from flat_rasa.train_e5 import write
from streaming_tts.codec import MimiCodec


def download(part, key):
    tag = part["tag"]
    file = Path(tag + ".enc")
    for attempt in range(4):
        try:
            with requests.get(part["url"], stream=True, timeout=(15, 180)) as r, file.open("wb") as f:
                r.raise_for_status()
                for piece in r.iter_content(2**20):
                    f.write(piece)
            if digest(file) != part["sha"]:
                raise ValueError("Checksum")
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    target = Path(".") if tag == "assets" else Path("waves") / tag
    unpack(file, target, tag, key)
    file.unlink()
    if tag == "assets":
        assert all(digest(Path(k)) == v for k, v in part["files"].items())
        return
    return [(k, target / (k + ".flac")) for k in part["members"]]


def send(probe, name, files, key):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, str(p))
    nonce = os.urandom(12)
    body = nonce + AESGCM(key).encrypt(nonce, buf.getvalue(), name.encode())
    put, get = probe["outputs"][name]
    for attempt in range(4):
        try:
            r = requests.put(
                put, data=body, headers={"Content-Type": "application/octet-stream"}, timeout=180
            )
            r.raise_for_status()
            r = requests.get(get, timeout=180)
            r.raise_for_status()
            assert sha(r.content) == sha(body)
            return sha(buf.getvalue())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def archive(path, arrays):
    with path.open("wb") as f:
        np.savez(f, **arrays)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files) == set(arrays) and all(np.array_equal(a, z[k]) for k, a in arrays.items())
    return digest(path)


@torch.inference_mode()
def encode_chunks(c, parts, notify, src):
    rows = {r["clip_id"]: r for r in src["rows"]}
    assert len(rows) == 11748 and sum(r["split"] == "train" for r in rows.values()) == 11628
    codes = {}
    levels = []
    now = time.monotonic()
    for n, part in enumerate(parts):
        clips = []
        for k, path in part.result():
            r = rows[k]
            assert (
                digest(path) == r["audio_sha256"] and k not in codes and r["split"] in ("train", "validation")
            )
            a, sr = sf.read(path, dtype="float32")
            assert sr == 24000 and len(a) == r["samples"]
            x, stats = normalize(a)
            old = float(10 * np.log10(np.mean(a.astype(float) ** 2)))
            if old >= -20 and stats["gain_db"] > 1e-6:
                raise ValueError("Unnecessary boost")
            clips.append(
                (
                    k,
                    x,
                    dict(
                        clip_id=k,
                        split=r["split"],
                        original_rms_db=old,
                        source_sha=r["audio_sha256"],
                        normalized_sha=sha(x.tobytes()),
                        **stats,
                    ),
                )
            )
        clips.sort(key=lambda row: len(row[1]))
        for i in range(0, len(clips), 24):
            batch = clips[i : i + 24]
            frames = (len(batch[-1][1]) + 1919) // 1920
            audio = np.zeros((len(batch), 1, frames * 1920), np.float32)
            for j, (_, x, _) in enumerate(batch):
                audio[j, 0, : len(x)] = x
            out = c.model.encode(torch.from_numpy(audio).to("cuda")).cpu().numpy()
            for j, (k, x, log) in enumerate(batch):
                y = out[j, :, : ((len(x) + 1919) // 1920)].T
                assert y.shape == ((len(x) + 1919) // 1920, 8) and y.min() >= 0 and y.max() < 2048
                codes[k] = y.astype(np.int16)
                levels.append(dict(log, code_sha=sha(codes[k].tobytes())))
        if n % 3 == 0 or n == len(parts) - 1:
            notify(stage="encoding", done=len(codes), total=len(rows), seconds=time.monotonic() - now)
    assert set(codes) == set(rows) and len(levels) == len(rows)
    with (ROOT / "normalization.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(levels[0]))
        w.writeheader()
        w.writerows(levels)
    return codes, dict(
        raised=sum(r["gain_db"] > 1e-6 for r in levels),
        reduced=sum(r["gain_db"] < -1e-6 for r in levels),
        unchanged=sum(abs(r["gain_db"]) <= 1e-6 for r in levels),
        limited=sum(r["peak_limited"] for r in levels),
        max_peak=max(r["peak_db"] for r in levels),
        median_rms=float(np.median([r["rms_db"] for r in levels])),
        rms_target=-20,
        ceiling=-1,
    )


def finalize(src, codes, norm):
    audit = read(ROOT / "audit.json")
    split = read(ROOT / "filtered-split.json")
    assert set(codes) == set(split["train"] + split["validation"]) and not set(codes) & set(split["test"])
    cert = {}
    for name, books in [("staged8.npz", 8), ("targets4.npz", 4)]:
        cert[name] = archive(ROOT / name, {k: z[:, :books] for k, z in codes.items()})
    norm["log_sha256"] = digest(ROOT / "normalization.csv")
    src["normalization"] = norm
    write(ROOT / "source.json", src)
    source = digest(ROOT / "source.json")
    split["source"] = source
    write(ROOT / "filtered-split.json", split)
    review = read(ROOT / "review.json")
    review["original_source"] = review["source"]
    review["source"] = source
    write(ROOT / "review.json", review)
    for name in (
        "source.json",
        "filtered-split.json",
        "inventory-e5.json",
        "panel-ids.json",
        "normalization.csv",
        "review.json",
    ):
        cert[name] = digest(ROOT / name)
    write(ROOT / "codes-verified.json", dict(cert))
    cert["codes-verified.json"] = digest(ROOT / "codes-verified.json")
    audit.update(files=cert, normalization=norm)
    write(ROOT / "audit.json", audit)
    return source


def reference(c, src, keys, codes):
    from e5_prep.main_asr import score_cuda
    from flat_rasa.e4_whisper import OUT

    folder = ROOT / "reference8"
    folder.mkdir(exist_ok=True)
    val = OUT / "validation"
    val.mkdir(exist_ok=True, parents=True)
    write(val / "panel-ids.json", keys)
    write(
        val / "e3-validation.json",
        [dict(clip_id=r["clip_id"], text=r["text"]) for r in src["rows"] if r["clip_id"] in keys],
    )
    for i, k in enumerate(keys):
        decode(c, codes[k], folder / f"REF-{i:02d}.wav")
    write(folder / "manifest.json", dict(modes=["REF"], keys=keys))
    score_cuda(folder)
    return read(folder / "scores.json")[0]


def check(probe, notify):
    os.umask(0o077)
    key = base64.b64decode(probe.pop("audio_key"))
    initialize(314159)
    assert torch.cuda.is_available() and "A40" in torch.cuda.get_device_name(0)
    src = read(ROOT / "source.json")
    assert digest(ROOT / "source.json") == probe["source"]
    notify(stage="loading")
    with ThreadPoolExecutor(6) as pool:
        assets = pool.submit(download, probe["assets"], key)
        parts = [pool.submit(download, p, key) for p in probe["parts"]]
        assets.result()
        codec = MimiCodec(Path("artifacts/mimi/receipt.json"), device="cuda", codebooks=8)
        if probe.get("reuse"):
            import shutil
            saved = ROOT.parent / "normalized-main"
            audit = read(saved / "audit.json")
            assert probe["reuse_source"] == digest(saved / "source.json")
            for file in [*audit["files"], "audit.json"]:
                if file != "audit.json":
                    assert digest(saved / file) == audit["files"][file]
                shutil.copyfile(saved / file, ROOT / file)
            with np.load(ROOT / "staged8.npz", allow_pickle=False) as z:
                codes = {k:z[k] for k in read(ROOT / "panel-ids.json")}
            src = read(ROOT / "source.json")
            source, norm = probe["reuse_source"], src["normalization"]
            hashes = {"targets":probe["reuse"]}
        else:
            codes, norm = encode_chunks(codec, parts, notify, src)
            source = finalize(src, codes, norm)
            hashes = {"targets": send(probe, "targets", list(ROOT.glob("*.*")), key)}
    notify(stage="verified", normalization=norm, hashes=hashes)
    data = prepare()
    result = dict(
        device=torch.cuda.get_device_name(0),
        source=source,
        latency=[],
        normalization=norm,
        targets=digest(ROOT / "staged8.npz"),
    )
    notify(stage="reference", hashes=hashes)
    try:
        result["reference"] = reference(codec, src, read(ROOT / "panel-ids.json"), codes)
    except (RuntimeError, TimeoutError) as exc:
        result["reference"] = {"clips":0, "failed":True}
        write(ROOT / "reference8/diagnostic.json", {"detail":str(exc)[-1600:]})
    hashes["reference"] = send(probe, "reference", list((ROOT / "reference8").glob("*")), key)
    notify(stage="reference-saved", hashes=hashes, reference=result["reference"])
    for width in [192, 256, 320]:
        repeats = []
        for i in range(3):
            notify(stage="latency", width=width, repeat=i + 1, hashes=hashes)
            torch.manual_seed(314159)
            util = idle()
            r = trial(data, codec, width, 4, "cuda")
            repeats.append(dict(r, idle_gpu_util_pct=util))
        summary = dict(repeats[0])
        summary.update(
            repeats=repeats,
            p95_ms=max(r["p95_ms"] for r in repeats),
            rtf=max(r["rtf"] for r in repeats),
            passed=all(r["passed"] for r in repeats),
        )
        result["latency"].append(summary)
        write(ROOT / "width-results.json", result)
        hashes["timing"] = send(probe, "timing", [ROOT / "width-results.json"], key)
        notify(stage="width-saved", hashes=hashes, width=width)
    winners = [r for r in result["latency"] if r["passed"]]
    del codec
    torch.cuda.empty_cache()
    if winners:
        result.update(width=winners[-1]["width"], depth=4)

        def onstep(**event):
            notify(**event, hashes=hashes, width=result["width"])

        result["memorization"] = memorize(data, result["width"], 4, "cuda", onstep)
    write(ROOT / "device-check.json", result)
    hashes["checks"] = send(probe, "checks", [ROOT / "device-check.json"], key)

    def baseupdate(**event):
        if event["stage"] == "complete":
            write(ROOT / "gpu-first-audio.json", event)
            hashes["audible"] = send(probe, "audible", [ROOT / "gpu-first-audio.json"], key)
        else:
            notify(stage="base-" + event["stage"], hashes=hashes)

    audible(probe["base"], baseupdate)
    notify(
        stage="complete",
        source=probe["source"],
        hashes=hashes,
        width=result.get("width"),
        test_a=result.get("memorization"),
        reference=result["reference"],
    )
