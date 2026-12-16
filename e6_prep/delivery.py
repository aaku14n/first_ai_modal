"""Create an intake report. Do not misrepresent missing measurements as delivered clips."""

import json, random, statistics, unicodedata as ud, html, math
from collections import defaultdict, Counter
from urllib.parse import quote
from .rules import role, nfc, consent_for_clone


def group(rows, k):
    g = defaultdict(list)
    for r in rows:
        g[r[k]].append(r)
    return g


def seconds(g):
    return round(sum(r["duration"] for r in g), 3)


def distribution(a):
    if not a:
        return dict(n=0)
    a = sorted(a)
    return dict(
        n=len(a), min=a[0], median=statistics.median(a), p90=a[math.ceil(0.9 * len(a)) - 1], max=a[-1]
    )


def blocks(loss, n, cfg):
    return n == 0 or loss / n > cfg["quality"]["max_excluded_fraction"]


def merge_candidates(centroids, threshold):
    out = []
    for i, (a, x) in enumerate(sorted(centroids.items())):
        for b, y in sorted(centroids.items())[i + 1 :]:
            d = math.hypot(*x) * math.hypot(*y)
            if not d:
                raise ValueError("Empty speaker embedding")
            score = sum(v * w for v, w in zip(x, y, strict=True)) / d
            if score >= threshold:
                out.append(dict(left=a, right=b, similarity=score, decision="pending"))
    return out


def nested_clone(enroll, test, consent):
    if not consent_for_clone(consent):
        raise ValueError("No cloning consent")
    if len({r["speaker_id"] for r in enroll + test}) != 1 or len(
        {r["clip_id"] for r in enroll + test}
    ) != len(enroll + test):
        raise ValueError("Expected one held-out voice, unique clips")
    if not 20 <= len(test) <= 30 or {r["source_id"] for r in enroll} & {r["source_id"] for r in test}:
        raise ValueError("Invalid clone test")
    windows = {}
    ids = []
    total = 0
    for row in sorted(enroll, key=lambda r: r["clip_id"]):
        total += row["duration_s"]
        ids.append(row["clip_id"])
        for m in [5, 10, 30]:
            if total >= m * 60:
                windows.setdefault(str(m), ids.copy())
    if len(windows) != 3:
        raise ValueError("Insufficient enrollment")
    return windows


def prepare(rows, cfg, summary, old_split, panel, root):
    from .plan import save, table

    dest = root / cfg["batch_id"]
    dest.mkdir(exist_ok=True)
    if not set(panel) <= set(old_split["validation"]) or len(panel) != 15:
        raise ValueError("SYSPIN panel drift")
    train = [r for r in rows if r["split"] == "train"]
    splits = {
        s: sorted(r["clip_id"] for r in rows if r["split"] == s) for s in ["train", "validation", "test"]
    }
    save(
        dest / "splits.proposed.json",
        dict(
            input_only=splits,
            syspin_fixed={k: old_split[k] for k in ("validation", "test")},
            panel_syspin=panel,
            clone_enroll={},
            clone_test=[],
            prompts_required=cfg["splits"]["prompts"],
            frozen=False,
        ),
    )
    speakers = []
    for k, g in group(rows, "speaker").items():
        mins = seconds(g) / 60
        sp = group(g, "split")
        speakers.append(
            dict(
                candidate_label=k,
                speaker_id="",
                display_name=k,
                gender=g[0]["gender"],
                age_group="unknown",
                accent="unknown",
                voice_notes="",
                sources=" ".join(sorted(set(x["source_id"] for x in g))),
                minutes_total=round(mins, 3),
                **{"minutes_" + s: round(seconds(sp[s]) / 60, 3) for s in ["train", "validation", "test"]},
                role=role(mins, cfg["speakers"]),
                consent="unknown",
                consent_ref="",
                embedding_centroid="",
                reported_purity_mean=round(statistics.mean(x["checks"]["purity"] for x in g), 4),
                similarity_mean="",
                train=len(sp["train"]),
                validation=len(sp["validation"]),
                test=len(sp["test"]),
            )
        )
    speakers.sort(key=lambda x: -x["minutes_total"])
    table(dest / "speakers.provisional.csv", speakers, list(speakers[0]))
    sources = []
    for k, g in group(rows, "source_id").items():
        r = g[0]
        sources.append(
            dict(
                source_id=k,
                origin="podcast"
                if r["kind"] == "podcasts"
                else ("librivox" if "librivox" in k.lower() else "other"),
                title=r["title"],
                url=r["url"],
                license=r["license"],
                license_ref=r["license_ref"],
                speakers=" ".join(sorted(set(x["speaker"] for x in g))),
                minutes=round(seconds(g) / 60, 3),
                downloaded_at="",
                split=r["split"],
                clips=len(g),
                cleared=r["cleared"],
            )
        )
    table(root / "sources.csv", sources, list(sources[0]))
    save(
        dest / "source-evidence.template.json",
        {
            s["source_id"]: dict(
                license=s["license"], license_ref=s["license_ref"], training_allowed=s["cleared"]
            )
            for s in sources
        },
    )
    low = [r for r in rows if r["checks"]["purity"] < cfg["speakers"]["purity"]]
    candidates = [r for r in rows if r["cleared"]]
    reasons = Counter("license_unknown" for r in rows if not r["cleared"])
    with (dest / "intake.jsonl").open("w", encoding="utf8") as f:
        for r in rows:
            rec = dict(
                input_clip_id=r["clip_id"],
                input_source_id=r["source_id"],
                input_speaker_id=r["speaker"],
                input_split=r["split"],
                start_s=r["start_s"],
                end_s=round(r["start_s"] + r["duration"], 4),
                duration_s=r["duration"],
                text_raw=nfc(r["text"]),
                text_source=r["text_source"],
                original_text_utf8_sha256=__import__("hashlib").sha256(r["text"].encode()).hexdigest(),
                text_norm=nfc(r["text"]),
                text_punct=None,
                sentence_type="unknown",
                input_phones=[nfc(p) for p in r["phonemes"]],
                style=r["style"],
                emotion=r["emotion"],
                intensity=int(r["intensity"]),
                label_source="source_metadata",
                label_confidence=None,
                reported_checks=r["checks"],
                asr={"vosk": {"text": nfc(r["text"]), "confidence": r["asr"]["vosk_conf"]}},
                license=r["license"],
                license_ref=r["license_ref"],
                object=r["ref"],
                status="excluded" if not r["cleared"] else "pending_gpu",
                exclude_reason="license_unknown" if not r["cleared"] else None,
            )
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    sample = []
    rng = random.Random(cfg["audit"]["seed"])
    groups = group([r for r in train if r["audit"]], "kind")
    for kind, g in sorted(groups.items()):
        n = min(len(g), cfg["audit"]["human_clips"] // len(groups))
        for r in rng.sample(sorted(g, key=lambda x: x["clip_id"]), n):
            sample.append(
                dict(
                    clip_id=r["clip_id"],
                    kind=kind,
                    voice_label=r["speaker"],
                    text=r["text"],
                    edges="",
                    transcript="",
                    speaker="",
                    labels="",
                    notes="",
                    wav="https://storage.googleapis.com/"
                    + r["ref"]["bucket"]
                    + "/"
                    + quote(r["ref"]["name"])
                    + "?generation="
                    + str(r["ref"]["generation"]),
                )
            )
    table(dest / "listening-20.csv", sample, list(sample[0]))
    make_listen(sample, dest)
    sales = {
        key: {
            name: dict(clips=len(g), hours=round(seconds(g) / 3600, 5))
            for name, g in group(rows, key).items()
        }
        for key in ["source_id", "speaker", "split", "style", "emotion", "gender", "text_source"]
    }
    report = dict(
        stage="metadata_only",
        summary=summary,
        counts_before_checks=sales,
        quality={
            k: distribution([r["checks"][k] for r in rows])
            for k in ["snr", "pesq", "stoi", "si_sdr", "lead_ms", "trail_ms", "max_pause_s", "purity"]
        },
        pending=[
            "speaker clustering and listening confirmation",
            "dual ASR",
            "alignment and punctuation",
            "noise, effects, levels, bandwidth",
            "REF8",
            "fixed new panels",
            "human listening",
        ],
        speaker_roles_provisional=Counter(s["role"] for s in speakers),
        speakers=speakers,
        exclusion_counts=reasons,
        excluded=len(rows) - len(candidates),
        loss_stop=blocks(len(rows) - len(candidates), len(rows), cfg),
        approved=0,
        human_check=dict(planned=len(sample), listened=0, passed=None),
        unknown_phonemes=0,
        raw_punctuation_clips=sum(any(ud.category(c)[0] == "P" for c in r["text"]) for r in rows),
        reported_purity_below_threshold=len(low),
        reported_purity_below_train=sum(r["split"] == "train" for r in low),
        purity_definition_verified=False,
        source_split_conflicts=sum(
            len({r["split"] for r in g}) > 1 for g in group(rows, "source_id").values()
        ),
        unknown_licenses=sum(not s["cleared"] for s in sources),
        nfc_text_changes=sum(nfc(r["text"]) != r["text"] for r in rows),
        nonstandard_legacy_ids=sum(
            r["clip_id"] != r["source_id"] + "_" + format(round(r["start_s"] * 1000), "08d") for r in rows
        ),
        agreement_cer=None,
        transcript_status={"pending": len(rows)},
        punct_source={"pending": len(rows)},
        internal_mark_share=None,
        post_normalization={"rms_db": None, "peak_db": None},
        ref8_cer=None,
    )
    save(dest / "report.json", report)
    (dest / "README.md").write_text(
        "# Hindi intake, 15 December 2026\n\nPrepared by the E6 metadata worker from the scraped-hi snapshot. Source files were left intact. This is a provisional inventory. Only a completed batch may publish clips.jsonl, audio, codes and frozen splits. Source evidence is pending for "
        + str(report["unknown_licenses"])
        + " sources. The listening sheet covers original files. Repeat listening on delivered audio before release.\n"
    )


def make_listen(sample, dest):
    esc = html.escape
    page = """<!doctype html><meta charset=utf-8><meta name=referrer content=no-referrer><meta name=viewport content="width=device-width,initial-scale=1"><title>Hindi · listening audit</title><style>body{font:16px/1.5 system-ui;color:#183d3a;background:#f0f6f5;margin:30px auto;padding:0 20px;max-width:980px}article{background:white;border-radius:12px;padding:18px;margin:15px 0}h3{font-weight:500}select,button,input{font:inherit;margin:4px 8px 4px 0;padding:6px;border:1px solid #9db3b0;border-radius:5px}button{background:#155e55;color:white}audio{width:100%}header{position:sticky;top:0;background:#f0f6f5;padding:10px 0}</style><h1>Hindi listening audit</h1><p>Seeded sample of original cloud clips. Check whether the ends are intact, words are correct, one voice speaks throughout, and labels fit. Opening the page does not download audio. Export your decisions before closing.</p><header><button onclick="exportReviews()">Save review ↓</button> <span id="count"></span></header>"""
    for i, r in enumerate(sample, 1):
        page += (
            '<article data-id="'
            + esc(r["clip_id"])
            + '"><b>'
            + str(i)
            + " · "
            + esc(r["kind"])
            + " · "
            + esc(r["voice_label"])
            + " · neutral · "
            + ("narration" if r["kind"] == "audiobooks" else "conversational")
            + "</b><h3 lang=hi>"
            + esc(r["text"])
            + '</h3><audio controls preload="none" src="'
            + esc(r["wav"])
            + '"></audio>'
        )
        for key in ["Edges", "Transcript", "Speaker", "Labels"]:
            page += (
                "<label>"
                + key
                + ' <select name="'
                + key.lower()
                + '"><option value="">Pending</option><option>Pass</option><option>Review</option><option>Fail</option></select></label>'
            )
        page += '<input placeholder="Notes" aria-label="Notes"></article>'
    page += """<script>
const cards=[...document.querySelectorAll('article')];
const results=()=>cards.map(c=>({clip_id:c.dataset.id,notes:c.querySelector('input').value,...Object.fromEntries([...c.querySelectorAll('select')].map(s=>[s.name,s.value]))}));
function update(){document.getElementById('count').textContent=results().filter(r=>r.edges&&r.transcript&&r.speaker&&r.labels).length+' of '+cards.length+' reviewed'}
function exportReviews(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(results(),null,2)],{type:'application/json'}));a.download='listening-decisions.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
document.onchange=update;update();document.addEventListener('play',e=>{for(const p of document.querySelectorAll('audio'))if(p!==e.target)p.pause()},true)</script>"""
    (dest / "listen.html").write_text(page, encoding="utf8")
