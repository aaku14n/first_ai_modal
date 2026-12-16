# ruff: noqa: E501
# Inline HTML and CSS for the standalone listening sheet.
"""Build the R39 side-by-side listening sheet and paired, clip-level metrics."""

import csv
from html import escape
from statistics import mean, median

import numpy as np
import soundfile as sf

from streaming_tts.monitoring import distance, normalized

from .e4_batch1 import B
from .e4_plan import SETTINGS
from .e4_quality import table
from .e4_quick import OUT, TRAIN, inputs, read, sha

LABELS = {
    "original": "Original · 0.6",
    "gate03": "Gate · 0.3",
    "gate05": "Gate · 0.5",
    "gate06": "Gate · 0.6",
    "gate08": "Gate · 0.8",
}


def records(name):
    with (OUT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def diff(a, b):
    return 100 * distance(a, b) / len(a)


def main():
    keys = inputs()["keys"]
    by_id = {r["clip_id"]: r for r in read(B / "source.json")["rows"] if r["split"] == "validation"}
    phone = {r["mode"]: r for r in records("phone-summary.csv")}
    details = []
    summary = []
    stats = {}
    clips = []
    for i, k in enumerate(keys):
        a = sf.read(OUT / f"original-{i:02}.wav")[0]
        b = sf.read(TRAIN / f"speech/best/stream-60ms-{i:02}.wav")[0]
        assert len(a) == len(b) and np.corrcoef(a, b)[0, 1] > 0.9999
        old, new = [np.load(OUT / f"{m}-{i:02}.npy") for m in ("original", "gate06")]
        n = min(len(old), len(new))
        assert np.array_equal(old[:n], new[:n])
        clips.append(dict(id=k, expected=by_id[k]["text"], seconds=by_id[k]["samples"] / 24000, versions=[]))
    for mode in LABELS:
        rows = read(OUT / f"{mode}.done.json")
        assert [r["clip_id"] for r in rows] == keys
        for i, (key, r) in enumerate(zip(keys, rows, strict=True)):
            path = OUT / f"{mode}-{i:02}.wav"
            assert sha(path) == r["sha256"]
            assert r["received_words"] == r["total_words"]
            if mode != "original" and not r["frame_cap"]:
                assert 0 <= r["arrival"] <= r["frames"] - 1 <= r["arrival"] + 5
            tr = path.with_suffix(".json")
            cer = wer = None
            hyp = ""
            if tr.exists():
                d = read(tr)
                assert d["sha256"] == r["sha256"] and d["settings"] == SETTINGS["evaluation"]["whisper"]
                hyp = d["text"]
                s, t = normalized(by_id[key]["text"]), normalized(hyp)
                cer = min(100, diff(s.replace(" ", ""), t.replace(" ", "")))
                wer = diff(s.split(), t.split())
            r.update(cer=cer, wer=wer, seconds=0.08 * r["frames"], text=hyp)
            clips[i]["versions"].append(dict(name=LABELS[mode], audio=path.name, **r))
            details.append(r)
        stats[mode] = rows
        done = [r for r in rows if r["cer"] is not None]
        complete = len(done) == len(keys)

        def avg(k, rows=rows):
            return mean(r[k] for r in rows)

        summary.append(
            dict(
                mode=mode,
                scored=len(done),
                cer=avg("cer") if complete else None,
                median_cer=median(r["cer"] for r in rows) if complete else None,
                wer=avg("wer") if complete else None,
                before_focus=sum(r["early"] for r in rows),
                overrun=sum(r["overrun"] for r in rows),
                forced=sum(r["forced"] for r in rows),
                frame_cap=sum(r["frame_cap"] for r in rows),
                duration_mae=avg("duration_error"),
                repeat_pct=100 * avg("repeats"),
                ctc_per=float(phone[mode]["per_pct"]),
            )
        )
    table(OUT / "comparison.csv", summary)
    table(OUT / "clip-comparison.csv", details)
    paired = []
    for a, b in [
        ("original", "gate06"),
        ("original", "gate03"),
        ("original", "gate05"),
        ("original", "gate08"),
        ("gate06", "gate08"),
        ("gate03", "gate08"),
        ("gate05", "gate08"),
    ]:
        for metric in ["cer", "wer", "duration_error"]:
            if any(r[metric] is None for r in stats[a] + stats[b]):
                continue
            delta = np.array([y[metric] - x[metric] for x, y in zip(stats[a], stats[b], strict=True)])
            lower, upper = np.quantile(
                np.random.default_rng(314159).choice(delta, (10000, len(delta))).mean(1), [0.025, 0.975]
            )
            paired.append(
                dict(
                    baseline=a,
                    variant=b,
                    metric=metric,
                    mean_change=delta.mean(),
                    better=int((delta < 0).sum()),
                    tied=int((delta == 0).sum()),
                    worse=int((delta > 0).sum()),
                    low95=lower,
                    high95=upper,
                )
            )
    table(OUT / "paired.csv", paired)
    page = [
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E4 · Round 39 listening sheet</title>
<style>body{max-width:1030px;margin:34px auto;padding:0 20px;font:16px/1.5 system-ui;color:#16293c;background:#f7f8fa}h1{letter-spacing:-1.2px}h2{margin-top:32px}table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums;background:white}td,th{padding:10px;border-bottom:1px solid #dbe0e5}td:first-child,th:first-child{text-align:left}th{background:#19334d;color:white;font-weight:500}select{font:inherit;padding:8px}section{display:none}section.active{display:block}article{background:white;padding:12px;margin:8px 0;display:grid;grid-template-columns:minmax(225px,36%) 1fr;gap:20px;align-items:center}audio{width:100%}small{color:#516577;display:block}a{color:#105890}div{overflow:auto}p[lang]{font-size:20px} @media(max-width:660px){article{grid-template-columns:1fr}}</style>
<body><small>SYSPIN HINDI &nbsp; / &nbsp; E4 &nbsp; / &nbsp; ROUND 39</small><h1>Where does the voice stop?</h1>
<p>15 unseen sentences, the same model and the same sampling seeds. Compare the two 0.6 rows to isolate the stop gate. Then compare temperatures with the gate enabled.</p>
<div><table><tr><th>Decoder</th><th>CER</th><th>WER</th><th>Early</th><th>Forced</th><th>Limit</th><th>Length error</th><th>Repeats</th></tr>"""
    ]

    def pct(x):
        return "Pending" if x is None else f"{x:.1f}%"

    for r in summary:
        page.append(
            f"""<tr><td>{LABELS[r["mode"]]}</td><td>{pct(r["cer"])}</td><td>{pct(r["wer"])}</td><td>{r["before_focus"]}</td><td>{r["forced"]}</td><td>{r["frame_cap"]}</td><td>{r["duration_mae"]:.2f} s</td><td>{pct(r["repeat_pct"])}</td></tr>"""
        )
    page.append(
        """</table></div><p>Early means the model requested a stop before focus reached the last phone and playback stopped there. Forced means the five-frame grace period expired. Limit counts clips that reached the 188-frame safety cap. A correct stop does not prove the last word was spoken.</p><small>Local Hindi Whisper, 440 tokens. Per-clip CER capped at 100%. WER includes insertions. Length error is the mean absolute difference from the recording. Repeats measure consecutive first-codebook matches.</small><h2>Listen side by side</h2><label>Validation clip &nbsp;<select id="clip">"""
    )
    for i, c in enumerate(clips):
        page.append(f"""<option value="{i}">{i + 1:02} · {escape(c["id"].split("_f_")[-1])}</option>""")
    page.append("</select></label>")
    for i, c in enumerate(clips):
        page.append(
            f"""<section><p lang="hi">{escape(c["expected"])}</p><article><div>Recorded codes · 4 books<audio controls preload="none" src="../speech/best/REF-{i:02}.wav"></audio></div><small>Reference recording · {c["seconds"]:.2f} s</small></article>"""
        )
        for v in c["versions"]:
            why = (
                "Frame limit"
                if v["frame_cap"]
                else "Forced stop"
                if v["forced"]
                else "Stopped before final focus"
                if v["early"]
                else "Stop signal"
            )
            page.append(
                f"""<article><div>{v["name"]}<audio controls preload="none" src="{v["audio"]}"></audio></div><div><small>{why} · {v["seconds"]:.2f} s · CER {pct(v["cer"])} · WER {pct(v["wer"])}</small><span lang="hi">{escape(v["text"])}</span></div></article>"""
            )
        page.append("</section>")
    page.append("""<h2>What to check next</h2><p>The CTC recognizer makes errors on real audio too. Compare each sound against the four-codebook reference. Treat rare phones and small changes cautiously.</p><p><a href="phones.csv">Per-phone scores</a> · <a href="g2p.csv">Runtime phonemes</a> · <a href="clip-comparison.csv">Clip metrics</a> · <a href="paired.csv">Paired differences</a></p>
<script>const clip=document.querySelector('#clip');function select(){document.querySelectorAll('audio').forEach(a=>a.pause());document.querySelectorAll('section').forEach((s,i)=>s.classList.toggle('active',i===+clip.value))}clip.onchange=select;select();document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(e.target!==a)a.pause()}),true)</script></body></html>""")
    (OUT / "listen.html").write_text("".join(page))
    if (OUT / "scores.json").is_file():
        s = {r["mode"]: r for r in read(OUT / "scores.json")}
        for r in summary:
            assert abs(r["cer"] - s[r["mode"]]["mean_capped_cer"]) < 1e-6
            assert abs(r["wer"] - s[r["mode"]]["mean_wer"]) < 1e-6


if __name__ == "__main__":
    main()
