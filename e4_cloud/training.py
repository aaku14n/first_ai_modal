"""E4 CUDA trial, training, and independent snapshot and speech uploads."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .worker import TRAIN, D as BASE, read, run

D = BASE / "batch1"


def entries(root):
    return [(f, f) for f in sorted(root.rglob("*")) if f.is_file() and not f.is_symlink()]


def frozen_round(n):
    # Only the checkpoint and numbered preview files are immutable. Freeze changing tables now.
    files = [
        TRAIN / f"{kind}-{n}.{ext}"
        for kind, ext in (
            ("map", "json"),
            ("pred", "npz"),
            ("val", "npz"),
            ("oracle", "npz"),
            ("round", "pt"),
        )
    ]
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)
    return [(f, f) for f in files] + [
        (TRAIN / k, (TRAIN / k).read_bytes())
        for k in ("info.json", "validation-preview.json", "metrics.csv", "free-clips.csv", "status.json")
    ]


def evaluate(worker, label):
    import torch

    from flat_rasa.e4_benchmark import score

    from .speech import model

    root = TRAIN / "speech" / str(label)
    checkpoint = TRAIN / ("best.pt" if label == "best" else f"round-{label}.pt")
    worker.progress["speech_rendering"] = str(label)
    run(
        [sys.executable, "-u", "-m", "flat_rasa.e4_stream_eval", str(checkpoint), str(root)],
        f"speech-{label}.log",
        None,
    )
    worker.progress["speech_scoring"] = str(label)
    asr = model()
    score(root, asr)
    del asr
    torch.cuda.empty_cache()
    summaries = read(root / "scores.json")
    if len(summaries) != 5 or any(s["clips"] != 15 for s in summaries):
        raise RuntimeError("Incomplete speech panel")
    worker.send(f"training/speech-{label}", entries(root))
    worker.progress.update(speech_round=read(root / "manifest.json")["round"], speech_scores=summaries)


def prepare(worker):
    from flat_rasa import train_e4

    worker.progress.update(stage="Mimi encoding · trimmed starts")
    run([sys.executable, "-u", "-m", "flat_rasa.e4_batch1", "encode"], "encode.log", None)
    worker.progress["stage"] = "Lookahead, stop and cache tests"
    run([sys.executable, "-m", "pytest", "-q", "flat_rasa/test_e4.py"], "unit.log", None)
    worker.progress.update(
        codebooks=read(D / "codes-verified.json"),
        cache=read(D / "cache-check.json"),
        stage="CUDA check · 16 longest clips",
    )
    run([sys.executable, "-u", "-m", "flat_rasa.train_e4", "--gpu-check"], "gpu-check.log", None)
    worker.progress.update(gpu_check=read(D / "gpu-check.json"))
    worker.send(
        "training/encoded",
        [
            (D / name, D / name)
            for name in (
                "staged8.npz",
                "targets4.npz",
                "gate.json",
                "codes-verified.json",
                "cache-check.json",
                "gpu-check.json",
            )
        ]
        + [(Path(f), Path(f)) for f in ("unit.log", "encode.log", "gpu-check.log")],
    )
    gate = read(D / "gate.json")
    if not gate["automatic_checks_pass"] or not all(gate["checks"].values()):
        raise RuntimeError("Preparation is not complete")
    worker.progress["stage"] = "CUDA trial · fresh weights"
    run([sys.executable, "-u", "-m", "flat_rasa.train_e4", "--trial"], "trial.log", None)
    trial = read(D / "trial-passed.json")["metrics"]
    if (
        trial["batch_size"] != 16
        or trial["training_clips"] != gate["training_count"]
        or not trial["last10"] < trial["first10"]
    ):
        raise RuntimeError("Trial did not meet E4 requirements")
    worker.send(
        "training/trial",
        entries(D / "trial-batch16")
        + [(f, f) for f in [D / "trial-passed.json", D / "e4-plan.json", Path("trial.log")]],
    )
    return trial


def train(worker):
    from flat_rasa import train_e4

    if "training/trial" in worker.cfg["gets"]:
        worker.progress.update(stage="Verifying saved Mimi codes and trial")
        run([sys.executable, "-m", "pytest", "-q", "flat_rasa/test_e4.py"], "retry-unit.log", None)
        trial = read(D / "trial-passed.json")["metrics"]
        assert (
            trial["training_clips"] == 4535
            and trial["batch_size"] == 16
            and trial["first10"] > trial["last10"]
        )
        worker.progress.update(
            codebooks=read(D / "codes-verified.json"),
            cache=read(D / "cache-check.json"),
            gpu_check=read(D / "gpu-check.json"),
            reused_trial=True,
        )
    else:
        trial = prepare(worker)
    worker.progress.update(stage="E4 training", trial=trial)
    jobs = []
    with ThreadPoolExecutor(max_workers=1) as speech:

        def completed(n):
            files = frozen_round(n)
            worker.send(
                f"training/view-{n:02}", [(path, body) for path, body in files if path.suffix != ".pt"]
            )
            worker.send(f"training/round-{n:02}", files)
            worker.progress["completed_round"] = n
            if n in (10, 20, 30, 40):
                jobs.append(speech.submit(evaluate, worker, n))
            for job in worker.jobs:
                if job.done():
                    job.result()

        train_e4.main(train=True, after_round=completed)
        worker.progress["stage"] = "Finishing speech checks"
        jobs.append(speech.submit(evaluate, worker, "best"))
        for job in jobs:
            job.result()
    worker.progress["stage"] = "Publishing final checkpoints"
    worker.send(
        "training/final",
        [(f, f) for f in TRAIN.iterdir() if f.is_file() and not f.name.startswith("round-")]
        + entries(Path("artifacts/live")),
    )
