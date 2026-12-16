"""Transcribe five fixed validation generations without prompts. Keep ASR separate from training."""

import csv
import json
import time
from pathlib import Path

from faster_whisper import WhisperModel

from streaming_tts.monitoring import Monitor, TelemetryClient, distance, normalized, speech_scores

from .settings import OUT, ROOT


def read(path):
    return json.loads(path.read_text())


def csv_write(name, rows):
    f = OUT / (name + ".tmp")
    with f.open("w", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    f.replace(OUT / name)


def publish(status, results):
    new = []
    for row in status["rounds"]:
        metrics = results.get(row["round"], {})
        new.append(
            {
                **row,
                **{
                    k: metrics.get(k, "")
                    for k in ("wer_pct", "cer_pct", "evaluated_prompts", "exact_matches")
                },
            }
        )
    if new:
        csv_write("metrics-with-speech.csv", new)


def load_asr():
    model_root = (
        Path.home() / ".cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots"
    )
    return WhisperModel(
        str(next(model_root.glob("*/model.bin")).parent),
        device="cpu",
        cpu_threads=4,
        compute_type="int8",
        local_files_only=True,
    )


def transcribe(model, path):
    segments, _ = model.transcribe(
        str(path),
        language="hi",
        beam_size=1,
        temperature=0,
        condition_on_previous_text=False,
        vad_filter=False,
        max_new_tokens=440,
    )
    return " ".join(s.text.strip() for s in segments).strip()


def main():
    info = read(OUT / "info.json")
    labels = read(OUT / "display.json")
    keys = read(OUT / "validation-preview.json")
    assert len(keys) == 5 and set(keys) <= {
        r["clip_id"]
        for r in map(json.loads, (OUT / "phones.jsonl").read_text().splitlines())
        if r["split"] == "validation"
    }
    paths = {r["clip_id"]: ROOT / r["audio"] for r in read(ROOT / "artifacts/rasa-three/source.json")["rows"]}
    model = load_asr()
    mon = Monitor(ROOT / "artifacts/live")
    client = TelemetryClient(info["identity"], mon.token)
    folder = OUT / "validation-audio"
    output = OUT / "transcripts"
    output.mkdir(exist_ok=True)
    results = {}
    all_rows = []
    original = False
    last = 0
    while True:
        status = read(OUT / "status.json")
        count = len(status["rounds"])
        if count != last:
            publish(status, results)
            last = count
        ready = [i for i in range(1, count + 1) if i not in results and (folder / f"ready-{i}").exists()]
        if not original and results:
            n = 0
        elif ready:
            priorities = [1, count] if status["state"] == "paused" else [1]
            priorities += [i for i in ready if i % 5 == 0] + ready
            n = next(i for i in priorities if i in ready)
        elif status["state"] == "paused" and len(results) == count:
            break
        else:
            time.sleep(1)
            continue
        start = time.monotonic()
        rows = []
        for key in keys:
            path = folder / f"r{n}-{key}.wav" if n else paths[key]
            f = output / f"{n}-{key}.json"
            if not f.exists():
                text = transcribe(model, path)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(text, ensure_ascii=False))
                tmp.replace(f)
            text = read(f)
            a, b = normalized(labels[key]), normalized(text)
            rows.append(
                dict(
                    round=n,
                    clip_id=key,
                    category="val_a",
                    expected=labels[key],
                    recognized=text,
                    word_edits=distance(a.split(), b.split()),
                    words=len(a.split()),
                    character_edits=distance(a.replace(" ", ""), b.replace(" ", "")),
                    characters=len(a.replace(" ", "")),
                )
            )
        scores = speech_scores(rows)
        assert scores["evaluated_prompts"] == 5
        all_rows.extend(rows)
        csv_write("speech-details.csv", sorted(all_rows, key=lambda r: r["round"]))
        if n:
            results[n] = scores
            publish(read(OUT / "status.json"), results)
            step = status["rounds"][n - 1]["updates"] - info.get("offset", 0) * (info["training"] // info["batch"])
            # A resumed trial may extend its range while an ASR worker is still running.
            kw = dict(label=read(OUT / "info.json")["label"], source="evaluator")
            try:
                client.emit(step, scores, **kw)
            except (ValueError, OSError):
                mon.ingest(dict(identity=info["identity"], step=step, metrics=scores, **kw))
        else:
            original = True
            (OUT / "asr-reference.json").write_text(json.dumps(scores))
        print(n, scores, "seconds", round(time.monotonic() - start, 1), flush=True)
    publish(status, results)


if __name__ == "__main__":
    main()
