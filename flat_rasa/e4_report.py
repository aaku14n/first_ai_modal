"""Build a local, read-only summary and listening panel for E4 dataset checks."""
# ruff: noqa: E501 -- embedded HTML content

import csv
import re
from datetime import datetime
from html import escape as esc
from pathlib import Path

from .e4_whisper import OUT, RUN, read


def rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def hms(x):
    h, d = divmod(round(x), 3600)
    m, s = divmod(d, 60)
    return f"{h} h {m:02} m {s:02} s"


def player(src):
    return f'<audio controls preload="none" src="{esc(src)}"></audio>'


def table(cols, items):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join(f"<th>{c}</th>" for c in cols)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in items)
        + "</tbody></table></div>"
    )


def report():
    base = read(OUT / "extra-2h-audit/summary.json")
    passes = re.findall(r"Alignment pass (\d+) (\S+)", (RUN / "align.log").read_text())
    asr = read(RUN / "whisper-progress.json")
    info = read(RUN / "gate.json") if (RUN / "gate.json").exists() else None
    source = read(RUN / "source.json")
    cand = [r for r in source["rows"] if r["split"] == "train"]
    panel = read(OUT / "validation/panel-ids.json")
    unit = (RUN / "unit.log").read_text().splitlines()[-1]
    eligible = (
        "Awaiting final checks"
        if not info
        else "Automatic checks passed"
        if info["automatic_checks_pass"]
        else "Training blocked by data checks"
    )
    title = "E4  /  Hindi speech data"
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
    <title>{title}</title><style>
    body{{font:16px/1.55 system-ui;background:#f6f8fa;color:#19283d;max-width:1100px;margin:auto;padding:4vw}}
    h1{{font-size:2.2rem;line-height:1.15;margin:8px 0}}h2{{font-size:1.25rem;margin:30px 0 8px}}
    .scroll{{overflow:auto}}table{{border-collapse:collapse;background:white;width:100%;text-align:left}}
    td,th{{padding:10px 14px;border-bottom:1px solid #dce3eb;vertical-align:top}}th{{background:#173350;color:white}}
    small,a{{color:#12656a}}audio{{width:240px;max-width:100%;display:block;margin-top:6px}}
    .state{{color:#673c0a;background:#fff1d6;padding:14px;border-left:4px solid #bd8323}}img{{width:100%}}
    .hi{{font-size:18px;min-width:250px}}summary{{cursor:pointer;padding:10px 0}}
    </style><small>SYSPIN • Single speaker • Neutral Hindi • {datetime.now().astimezone().strftime("%d %b %Y %H:%M %Z")}</small>
    <h1>{title}</h1><p class="state">{eligible}</p>"""
    if (RUN / "start-review/proposed-split.json").exists():
        q = RUN / "start-review"
        start = read(q / "summary.json")
        proposal = read(q / "proposed-split.json")
        eligible = "Training on hold · delayed starts under review"
        body = body[:body.index('<p class="state">')] + f'<p class="state">{eligible}</p>'
        body += f"""<h2>Batch 1 options</h2>
        <p>The separate working copies leave {len(proposal['hold'])} unresolved starts. Excluding those clips removes {hms(proposal['held_seconds'])}. Trimming {proposal['needs_encoding']} copies removes another {hms(start['seconds_removed'])}. All original audio and validation codes remain unchanged.</p>"""
        body += table(["Scope","Clips","Audio"],[
            ["Original alignment pass",str(info['training_count']),hms(info['seconds'])],
            ["After trimming only",str(info['training_count']),hms(start['training_seconds'])],
            ["Proposed, after setting aside late starts",str(len(proposal["train"])),hms(proposal['training_seconds'])]])
        body += f"""<p>With these exclusions the review rate would reach {proposal['review_including_late']:.2%}, above the 3% limit. Two of five training previews would need substitutes. The 120 validation clips and 20 reserved test IDs stay fixed. The new audio needs fresh Mimi codes.</p>
        <a href="start-review/held.csv">Unresolved starts</a> · <a href="start-review/after.csv">All onset checks</a> · <a href="start-review/phone-spans.csv">Shifted phonemes</a> · <a href="start-review/proposed-split.json">Proposed split</a>
        <h2>Start and end audit</h2>
        <p>Initial quiet ends at the first audible energy window. Sustained sound starts at three consecutive 10 ms windows at or above −40 dBFS. This is a proxy for speech onset. Trims require a later first CTC label, a short burst under 100 ms at most, no earlier recognized label and 50 ms of retained lead. No ends were trimmed.</p>"""
        orig=read(RUN/"gap-review/summary.json")['starts']['all']
        measures=[("Initial quiet · all", orig['initial_quiet_ms']),("Sustained onset · all before",orig['sustained_onset_ms']),("Sustained onset · all after",start['all']['sustained_onset_ms']),("Sustained onset · training after",start['train']['sustained_onset_ms'])]
        body+=table(["Scope","Median (ms)","P90 (ms)","Over 150 ms"],[[label,str(m['median']),str(m['p90']),str(m['over_150'])] for label,m in measures])
        body+=f"""<p>Training clips with late starts fell from {start['train']['prior']} to {len(proposal['hold'])} ({start['train']['late_pct']:.2f}%). Target below 2%. Median tail after sustained energy {start['train']['tail_median']:.0f} ms, P90 {start['train']['tail_p90']:.0f} ms.</p>
        <h2>Listen to the starts</h2><p>BOOK_03039 is a listening comparison only. Its initial consonant appeared at 540 ms, before sustained sound at 560 ms. The proposed cut at 490 ms was kept out of the training edits. The other ten are working copies.</p>"""
        body+=table(["Clip","Original","Trimmed preview","Cut (ms)"],[[esc(r['clip_id'].split('_f_')[-1])+' · '+esc(r['mode']),player(f"start-review/listen/{int(r['number']):02}-before.wav"),player(f"start-review/listen/{int(r['number']):02}-after.wav"),r['cut_ms']] for r in rows(q/'listen.csv')])
    body += table(
        ["Stage", "Recordings", "Duration or progress"],
        [
            ["Existing training candidates", "4,271", hms(base["prior"]["seconds"])],
            ["Additional recordings", "743", hms(base["candidate"]["seconds"])],
            ["Combined before alignment review", f"{len(cand):,}", hms(base["combined"]["seconds"])],
            ["Validation / test", "120 / 20", "Original E3 splits preserved"],
            ["Mimi codes", "5,134", "8 saved • first 4 verified for training"],
            ["CTC aligner", "5,014", f"{passes[-1][0]} of 30 passes • loss {passes[-1][1]}"],
            [
                "Hindi Whisper",
                f"{asr['scored']} of {asr['total']}",
                f"{asr['flagged']} flagged • median CER {asr['median_cer']:.2f}%",
            ],
            ["Streaming and data tests", "3 cache comparisons", esc(unit)],
        ],
    )
    body += "<p>Before alignment, 42 recordings over 15 seconds, 17 phoneme warnings and 5 duplicate sentences were set aside. No evaluation sentences overlap training.</p>"
    if info:
        body += f"""<h2>After alignment review</h2><p>{info["training_count"]:,} candidates • {hms(info["seconds"])} • {info["review"]} sent to review • {info["reserve"]} in reserve</p>"""
        body += table(
            ["Check", "Measured", "Required"],
            [
                ["Duration", hms(info["seconds"]), "9 to 10.5 hours"],
                ["Alignment coverage", f"{info['alignment_coverage']:.2%}", "At least 98%"],
                [
                    "Clips with a short phoneme before exclusions",
                    f"{info['short_phone_clips']} / 5,014",
                    "Diagnostic only",
                ],
                ["Review rate", f"{info['review_rate']:.2%}", "Below 3%"],
                ["Validation phones missing from training", str(len(info["missing_validation_phones"])), "0"],
            ],
        )
        body += '<p><a href="gate.json">All checks</a> · <a href="review.csv">Excluded recordings</a> · <a href="phone-timing.csv">Phoneme timings</a> · <a href="timing-checks.csv">Alignment scores</a></p>'
        body += "<p>Boundaries are estimates at 10 ms resolution. Review flags cover over 25% of sounds at most 10 ms, over three at either edge, a non-silence phone above 400 ms, or CTC loss over three times the median. Space tokens carry no duration. CTC peaks are uncalibrated scores.</p>"
    if (RUN / "frame-impact.json").exists():
        impact = read(RUN / "frame-impact.json")
        body += f"""<h2>Previous 20 ms check</h2>
        <p>{impact["short_sounds"]:,} estimated sounds shorter than 20 ms touch {impact["affected_frames"]:,} of {impact["frames"]:,} training frames ({impact["affected_pct"]:.3f}%). {impact['clips_short_only']} clips had only this flag. Another {impact['clips_multiple_flags']} had additional timing flags. A short estimate alone does not establish that a recording or transcript is wrong.</p>
        <p><a href="timing-examples/index.html">Listen and compare E3 with E4</a> · <a href="short-frames.csv">Affected frames and times</a></p>"""
    revision = RUN / "alignment-v2"
    if (revision / "comparison.json").exists():
        stats = read(revision / "comparison.json")
        body += "<h2>Four replacement checks</h2><p>The table compares earlier filters. The active targets remove sustained pauses of at least 100 ms but protect complete quiet consonants and 10 ms sounds. The stricter protection leaves 20 long sounds and 14 high-loss clips to review, with zero edge-run or short-fraction exclusions. These 34 exclusions recover 689 previously flagged clips.</p>"
        body += table(
            ["Filter", "Removed", "Recovered", "Kept before time cap", "Time"],
            [
                [
                    name,
                    str(stat["dropped"]),
                    str(stat["recovered"]),
                    str(stat["kept"]),
                    hms(stat["hours"] * 3600),
                ]
                for name, stat in [
                    (title, stats[k])
                    for title, k in [
                        ("Old rules", "original"),
                        ("Labeled duration", "as_labeled"),
                        ("Excluding quiet time", "excluding_quiet_windows"),
                    ]
                ]
            ],
        )
        body += table(
            ["Rule", "Labeled duration", "Excluding quiet time"],
            [
                [k, str(v), str(stats["long_after_quiet"] if k == "long_phone" else v)]
                for k, v in stats["reason_totals"].items()
            ],
        )
        alt = read(revision / "excluding_quiet_windows/gate.json")
        body += f"""<p>Seven clips exceeded both the full duration and CTC loss limits. The quiet-time estimate uses 10 ms windows below both the existing power and peak thresholds. Low energy can also occur in speech. This alternative reserves {alt['reserve']} clips for the duration cap, leaving {alt['training_count']:,} clips and {hms(alt['seconds'])}. No threshold or playback speed was changed on the recording.</p>
        <a href="alignment-v2/sample-decisions.csv">All decisions</a> · <a href="alignment-v2/long-spans.csv">Long sounds</a> · <a href="alignment-v2/excluding_quiet_windows/gate.json">Alternative checks</a>
        <h2>Five recovered clips</h2><p>All five show a continuous forward path without obvious edge collapse. Short red markers identify estimated durations under 20 ms. The gold path is constrained to go forward. It cannot independently verify the exact timing.</p>
        <img src="alignment-v2/recovered.png" alt="Five recovered alignment maps">"""
    if (RUN/'gap-review/summary.json').exists():
        body += """<h2>Actual pause targets before start trimming</h2><p>Blank bands carry zero position loss. Mimi frames and audio loss still cover each pause.</p><a href="gap-review/decisions.csv">Active timing decisions</a> · <a href="gap-review/pause-spans.csv">Gap times</a>
        <img src="gap-review/FINA_01554.png" alt="FINA timing comparison"><img src="gap-review/AGRI_02259.png" alt="AGRI timing comparison">"""
    body += "<h2>Duration by domain before alignment checks</h2>"
    body += table(
        ["Domain", "Clips", "Trimmed audio"],
        [
            (name.title(), str(len(group)), hms(sum(r["samples"] for r in group) / 24000))
            for name in sorted({r["domain"] for r in cand})
            for group in [[r for r in cand if r["domain"] == name]]
        ],
    )
    scores = rows(RUN / "e3-comparison/scores.csv")
    if scores:
        body += "<h2>E3 round 33 comparison</h2><p>15 fixed validation clips. CER is capped per clip. A loop means a three-word sequence repeats at least three times. Free generation uses E3 sampling.</p>"
        body += table(
            ["Mode", "Mean CER", "Median CER", "Mean WER", "Loops"],
            [
                [
                    s["mode"],
                    *[f"{float(s[n]):.2f}%" for n in ("mean_capped_cer", "median_capped_cer", "mean_wer")],
                    s["loop_clips"],
                ]
                for s in scores
            ],
        )
    body += "<h2>Validation listening check</h2><p>These players use recorded audio and recorded Mimi codes. None are E4 predictions.</p>"
    body += table(
        ["Original", "4 codebooks", "8 codebooks"],
        [
            [
                esc(k.split("_f_")[-1]) + player("../validation/" + k + ".flac"),
                player(f"../validation/check-{i}-4.wav"),
                player(f"../validation/check-{i}-8.wav"),
            ]
            for i, k in enumerate(panel[:3], 1)
        ],
    )
    if (RUN / "alignment-review-2.png").exists():
        body += "<h2>20 seeded alignment checks</h2>" + "".join(
            f'<a href="alignment-review-{i}.png"><img src="alignment-review-{i}.png" alt="Alignment plots {i}"></a>'
            for i in [1, 2]
        )
    flags = [r for r in rows(RUN / "whisper-results.csv") if r["flag"] == "True"]
    body += '<h2>Hindi transcript review</h2><p><a href="whisper-results.csv">Full comparison CSV</a> · Raw WAVs with over 30% CER appear here. Differences in spelling, transliteration or number formatting can also trigger a flag.</p>'
    if "mean_wer" in asr:
        body += f"""<p>Mean capped CER {asr['mean_capped_cer']:.2f}% · Median CER {asr['median_cer']:.2f}% · Mean WER {asr['mean_wer']:.2f}% on {asr['scored']} raw training recordings. E4 speech synthesis has separate measurements.</p>"""
    body += table(
        ["Recording / CER", "Dataset label", "Whisper"],
        [
            [
                esc(r["clip_id"].split("_f_")[-1])
                + f" · {float(r['cer_pct']):.1f}%"
                + player(Path(r["source"]).as_uri()),
                '<div class="hi" lang="hi">' + esc(r["expected"]) + "</div>",
                '<div class="hi" lang="hi">' + esc(r["recognized"]) + "</div>",
            ]
            for r in flags
        ],
    )
    body += "</html>"
    tmp = RUN / "report.tmp"
    tmp.write_text(body)
    tmp.replace(RUN / "report.html")


if __name__ == "__main__":
    report()
