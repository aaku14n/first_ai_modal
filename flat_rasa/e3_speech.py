"""SYSPIN's fixed 15 validation / 5 training speech panel, independent of training."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/syspin-hi-f-5h"
RUN = ROOT / "artifacts/clean-tts/wiki-depth/e3"
SIZES = {"validation": 15, "train": 5}


def panel():
    data = json.loads((DATA / "source.json").read_text())["rows"]
    rng = random.Random(314159)
    selected = []
    for part, size in SIZES.items():
        choices = sorted([r for r in data if r["split"] == part], key=lambda r: r["clip_id"])
        selected.extend(rng.sample(choices, size))
    assert len({r["clip_id"] for r in selected}) == 20
    return selected


def score_reference_or_round(asr, rows, n, mode):
    from . import e2_score as scoring

    assert (n == 0) == (mode == "reference")
    out = DATA / "mimi-reference" if n == 0 else RUN / "speech"
    out.mkdir(exist_ok=True, parents=True)
    details = []
    for i, r in enumerate(rows):
        path = out / f"{i}.wav" if n == 0 else out / f"{mode}-{n}-{i}.wav"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        f = out / f"{mode}-{n}-{i}.json"
        if f.exists():
            result = scoring.read(f)
            assert (
                result["clip_id"] == r["clip_id"] and result["sha256"] == sha and result["token_limit"] == 440
            )
        else:
            text = scoring.transcribe(asr, path)
            result = dict(
                round=n,
                mode=mode,
                split=r["split"],
                clip_id=r["clip_id"],
                expected=r["text"],
                recognized=text,
                token_limit=440,
                sha256=sha,
                **scoring.errors(r["text"], text),
            )
            scoring.write(f, json.dumps(result, ensure_ascii=False))
        details.append(result)
    rates = []
    for part, size in SIZES.items():
        samples = [r for r in details if r["split"] == part]
        assert len(samples) == size
        rates.append(dict(round=n, mode=mode, split=part, **scoring.rates(samples)))
    scoring.RUN = out
    scoring.table(f"{mode}-{n}.csv", details)
    scoring.write(out / f"{mode}-{n}-scores.json", json.dumps(rates))
    print(rates, flush=True)
    return rates


def window_summary(rows, end):
    output = []
    for mode in ("oracle", "free"):
        for part, size in SIZES.items():
            series = [
                r for r in rows if r["mode"] == mode and r["split"] == part and end - 25 < r["round"] <= end
            ]
            assert sorted(r["round"] for r in series) == list(range(end - 20, end + 1, 5))
            assert all(r["evaluated_prompts"] == size for r in series)
            fields = {k: sum(r[k] for r in series) / 5 for k in ("cer_pct", "wer_pct")}
            output.append(
                dict(
                    round=end,
                    mode=mode,
                    split=part,
                    evaluated_prompts=size,
                    exact_matches=sum(r["exact_matches"] for r in series),
                    first_round=end - 20,
                    observations=size * 5,
                    **fields,
                )
            )
    return output


def main():
    from . import e2_score as scoring

    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    rows = panel()
    model = scoring.load_asr()
    scores = score_reference_or_round(model, rows, 0, "reference")
    if not args.follow:
        return
    info = scoring.read(RUN / "info.json")
    assert info["speech_keys"] == [r["clip_id"] for r in rows]
    output = [dict(**r, first_round=0, observations=r["evaluated_prompts"]) for r in scores]
    scoring.RUN = RUN
    scoring.table("speech-metrics.csv", scores)
    scoring.write(RUN / "speech-metrics.json", json.dumps(scores))
    for n in info["speech_rounds"]:
        while not (RUN / "speech" / f"ready-{n}.json").exists():
            status = RUN / "status.json"
            if (
                status.exists()
                and scoring.read(status)["state"] == "paused"
                and len(scoring.read(status)["rounds"]) < n
            ):
                return
            time.sleep(3)
        assert scoring.read(RUN / "speech" / f"ready-{n}.json")["keys"] == info["speech_keys"]
        for mode in ["oracle", "free"]:
            scores.extend(score_reference_or_round(model, rows, n, mode))
        scoring.RUN = RUN
        scoring.table("speech-metrics.csv", scores)
        scoring.write(RUN / "speech-metrics.json", json.dumps(scores))
        if n >= 25:
            output.extend(window_summary(scores, n))
            scoring.table("speech-5-check-means.csv", output)


if __name__ == "__main__":
    main()
