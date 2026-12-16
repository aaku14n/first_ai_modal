"""Hindi CER from 4-codebook speech only. Separate the recorded-first diagnostic from free speech."""

import csv
import json
import time

from streaming_tts.monitoring import Monitor, TelemetryClient, distance, normalized

from .score_speech import load_asr, transcribe
from .settings import ROOT

RUN = ROOT / "artifacts/clean-tts/wiki-depth/e2"


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def table(name, rows):
    out = RUN / name
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(out)


def errors(expected, recognized):
    a, b = normalized(expected), normalized(recognized)
    x, y = a.replace(" ", ""), b.replace(" ", "")
    assert len(x) > 0
    return dict(
        characters=len(x),
        character_edits=distance(x, y),
        words=len(a.split()),
        word_edits=distance(a.split(), b.split()),
        exact=int(a == b),
    )


def rates(rows):
    return dict(
        cer_pct=100 * sum(r["character_edits"] for r in rows) / sum(r["characters"] for r in rows),
        wer_pct=100 * sum(r["word_edits"] for r in rows) / sum(r["words"] for r in rows),
        evaluated_prompts=len(rows),
        exact_matches=sum(r["exact"] for r in rows),
    )


def main():
    clips = read(RUN.parent / "e1/info.json")["clips"]
    assert len(clips) == 5
    asr = load_asr()
    mon = Monitor(ROOT / "artifacts/live")
    cache = RUN / "transcripts"
    cache.mkdir(exist_ok=True, parents=True)
    rows = []
    scores = {}

    def score(mode, n):
        group = []
        folder = "preview-audio" if mode == "free" else "oracle"
        for i, c in enumerate(clips):
            p = RUN / folder / f"r{n}-{i}.wav"
            f = cache / f"{mode}-{n}-{i}.json"
            while not p.exists():
                time.sleep(1)
            if not f.exists():
                write(f, json.dumps(transcribe(asr, p), ensure_ascii=False))
            text = read(f)
            group.append(
                dict(
                    round=n,
                    mode=mode,
                    clip_id=c["name"],
                    expected=c["text"],
                    recognized=text,
                    **errors(c["text"], text),
                )
            )
        rows.extend(group)
        table("speech-details.csv", rows)
        result = rates(group)
        scores[mode, n] = dict(**result, first_four_cer_pct=rates(group[:4])["cer_pct"])
        print(mode, n, scores[mode, n], flush=True)
        if mode == "oracle":
            info = read(RUN / "info.json")
            payload = dict(label=info["label"], source="evaluator")
            try:
                TelemetryClient(info["identity"], mon.token).emit(n * 59, result, **payload)
            except (OSError, ValueError):
                mon.ingest(dict(identity=info["identity"], step=n * 59, metrics=result, **payload))

    score("reference", 0)
    ref = scores["reference", 0]
    write(RUN / "asr-reference.json", json.dumps(ref))
    statusfile = RUN / "status.json"

    def publish(status):
        report = []
        lines = [
            f"# {RUN.name.upper()} · Four Mimi codebooks",
            "",
            "Five fixed Wikipedia training clips. Lower character error is better. Each "
            "score pools character edits across all five transcripts.",
            "",
            f"Real codebooks 1–4 scored {ref['cer_pct']:.2f}% CER. The first four clips "
            f"scored {ref['first_four_cer_pct']:.2f}%.",
            "The diagnostic supplies recorded codebook 1 and its length. E2 predicts "
            "2–4 and feeds back its previous four codes. The target is below 30% CER. "
            "This measures reconstruction on familiar clips.",
            "Free speech uses phonemes alone on the same five clips at round 1, every "
            "fifth round and the last round. A dash means unscored. Validation losses "
            "use all 56 validation clips. The checkpoint selection uses validation book "
            "1 loss.",
            "",
            "| Round | Real 1 + predicted 2–4 CER | Free CER | Validation loss 1 | "
            "Validation loss 2–4 | Under 30% |",
            "|---:|---:|---:|---:|---:|:---|",
        ]

        def fmt(x):
            return "—" if x == "" else f"{x:.2f}%"

        for record in status["rounds"]:
            n = record["round"]
            h = scores.get(("oracle", n), {})
            free = scores.get(("free", n), {})
            cer = h.get("cer_pct", "")
            passed = "" if cer == "" else ("yes" if cer < 30 else "no")
            report.append(
                dict(
                    **record,
                    **{k: h.get(k, "") for k in ref},
                    real_four_cer_pct=ref["cer_pct"],
                    under_30=passed,
                    free_cer_pct=free.get("cer_pct", ""),
                    free_wer_pct=free.get("wer_pct", ""),
                )
            )
            lines.append(
                f"| {n} | {fmt(cer)} | {fmt(free.get('cer_pct', ''))} | "
                f"{record['validation_book1']:.4f} | {record['validation_details']:.4f} | "
                f"{passed or '—'} |",
            )
        if report:
            table("metrics-with-speech.csv", report)
        observed = [(r["cer_pct"], r["round"]) for r in report if r["cer_pct"] != ""]
        if observed:
            best, n = min(observed)
            lines[2:2] = [
                f"Best diagnostic CER so far is {best:.2f}% at round {n}. {len(observed)} of "
                f"{len(report)} completed rounds have scores.",
                "",
            ]
        write(RUN / "summary.md", "\n".join(lines) + "\n")

    n = 1
    last = -1
    while True:
        if not statusfile.exists():
            time.sleep(1)
            continue
        status = read(statusfile)
        count = len(status["rounds"])
        if count != last:
            publish(status)
            last = count
        if n > count:
            if status["state"] == "paused":
                if count and ("free", count) not in scores:
                    score("free", count)
                publish(status)
                return
            time.sleep(1)
            continue
        score("oracle", n)
        publish(read(statusfile))
        if n == 1 or n % 5 == 0:
            score("free", n)
            publish(read(statusfile))
        n += 1


if __name__ == "__main__":
    main()
