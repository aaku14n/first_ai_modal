"""E6 decisions on label evidence only. No torch, cloud, or filesystem side effects."""

import math, unicodedata

from flat_rasa.e5_punct import parse, tokenize


class Hold(Exception):
    pass


def voice_check(segments, duration, cfg):
    times = []
    speakers = set()
    for seg in segments:
        a, b, s = seg.split() if isinstance(seg, str) else seg
        a, b = float(a), float(b)
        if not (s and math.isfinite(a) and math.isfinite(b) and 0 <= a < b <= duration + 0.25):
            raise ValueError("Bad diarization interval")
        speakers.add(str(s))
        times.extend([(a, 1, str(s)), (min(b, duration), -1, str(s))])
    active = {}
    start = 0
    speech = overlap = 0
    for t, delta, s in sorted(times):
        if active:
            speech += t - start
        if len(active) > 1:
            overlap += t - start
        active[s] = active.get(s, 0) + delta
        if active[s] == 0:
            del active[s]
        start = t
    flags = []
    if speech < cfg["min_speech_s"]:
        flags.append("insufficient_speech")
    if len(speakers) > 1:
        flags.append("speaker_change")
    if overlap > cfg["max_overlap_s"]:
        flags.append("overlapping_speech")
    return dict(
        speakers_detected=len(speakers), overlap_s=round(overlap, 3), speech_s=round(speech, 3), flags=flags
    )


def nfc(s):
    return unicodedata.normalize("NFC", s)


def punctuate(r, vocab, cfg):
    # Never infer a question from a recognizer or trust a proposed word substitution.
    import re

    raw = nfc(r["text"])
    cleaned = re.sub('[“”‘’"«»()\\[\\]]', "", raw).replace("'", "")
    words, marks, dots = parse(cleaned)
    if dots or not words or re.sub(r"[.,;:—–…।॥|?!]", " ", cleaned).split() != words:
        raise Hold("punctuation_mapping")
    # Multiple incompatible marks require review rather than silently dropping one.
    observed = re.findall(r"\.{3,}|[.,;:—–…।॥|?!]", cleaned)
    if len(observed) != len(marks) or (observed and cleaned[0] in ".,;:—–…।॥|?!"):
        raise Hold("punctuation_mapping")
    origin = {i: "original" for i in marks}
    question_source = r.get("text_source") in ("human", "human_corrected")
    sentence_type = (
        {"?": "question", "!": "exclamation", "।": "statement"}.get(marks.get(len(words) - 1), "unknown")
        if question_source
        else "unknown"
    )
    groups = []
    word = []
    for p in r["phonemes"]:
        if p != " ":
            word.append(p)
        else:
            groups.append(word)
            word = []
    if word or len(groups) != len(words) or not all(groups):
        raise Hold("word_phone_mapping")
    n = 0
    bounds = []
    for g in groups:
        n += len(g)
        bounds.append(r["ctc_ends_samples"][n - 1])
    pauses = []
    lengths = {}
    for a, b in r["gaps"]:
        if b - a < 24 * cfg["min_pause_ms"]:
            continue
        hits = [i for i, t in enumerate(bounds) if a <= t <= b]
        if len(hits) > 1:
            raise Hold("ambiguous_pause")
        i = hits[0] if hits else None
        pauses.append(dict(after_word=i, start_s=a / 24000, end_s=b / 24000))
        if i is not None:
            lengths[i] = max(lengths.get(i, 0), (b - a) / 24)
    if cfg["enabled"]:
        for i, ms in lengths.items():
            if i < len(words) - 1 and i not in marks and ms >= cfg["comma_pause_ms"]:
                marks[i] = ","
                origin[i] = "added_from_pauses"
        if cfg["terminal_danda"] and len(words) - 1 not in marks:
            marks[len(words) - 1] = "।"
            origin[len(words) - 1] = "added_from_pauses"
    text = " ".join(w + marks.get(i, "") for i, w in enumerate(words))
    x = tokenize(text, vocab, groups, terminal=False)
    if (
        parse(text)[0] != words
        or x["text_punct"] != text
        or [t for t in x["phone_ids"] if t <= 80] != [vocab[p] for p in r["phonemes"]]
    ):
        raise Hold("text_or_phone_drift")
    for m in x["marks"]:
        m.update(source=origin[m["word"]], pause_ms=lengths.get(m["word"], 0))
    sequence = []
    for i, g in enumerate(groups):
        sequence.append([nfc(p) for p in g])
        if i in marks:
            sequence.append([marks[i]])
    src = set(origin.values())
    x.update(
        text_raw=raw,
        text_original=raw,
        text_norm=" ".join(words),
        text_punct=text,
        style_id=r["style_id"],
        punct_source="mixed" if len(src) > 1 else next(iter(src), "original"),
        sentence_type=sentence_type,
        phoneme_words=sequence,
        pauses=pauses,
    )
    return x


def transcript_status(cer, cfg):
    if not math.isfinite(cer) or cer < 0:
        raise ValueError("Invalid CER")
    return "pass" if cer <= cfg["pass_cer"] else "review" if cer <= cfg["review_cer"] else "reject"


def role(minutes, cfg):
    return (
        "main"
        if minutes >= cfg["main_minutes"]
        else "secondary"
        if minutes >= cfg["secondary_minutes"]
        else "minor"
    )


def consent_for_clone(consent):
    return consent in ("yes_voice_cloning", "public_domain")


def decisions(row, cfg):
    from .shared_pool import shared_delivery
    pooled = cfg.get("batch")=="scraped-hi" and shared_delivery(row)
    q = cfg["quality"]
    reasons = []
    review = []
    if (
        not row.get("cleared")
        or row.get("license", "unknown") in ("unknown", "", "pending")
        or not row.get("license_ref")
    ):
        reasons.append("license_unknown")
    if row.get("transcript_status") == "reject":
        reasons.append("transcript_reject")
    elif row.get("transcript_status") != "pass":
        review.append("transcript_review")
    if (
        row.get("overlap")
        or row.get("speakers_detected", 0) > 1
        or (not pooled and row.get("speaker_purity", 1) < cfg["speakers"]["purity"])
    ):
        reasons.append("multi_speaker")
    if not q["min_duration_s"] <= row["duration_s"] <= q["max_duration_s"]:
        reasons.append("length")
    if row.get("lead_ms", 0) > q["max_lead_ms"] or row.get("cut_word"):
        reasons.append("edges")
    if (
        row.get("snr_db", q["min_snr"]) < q["min_snr"]
        or row.get("music")
        or row.get("effects")
        or row.get("bandwidth_hz", q["min_bandwidth_hz"]) < q["min_bandwidth_hz"]
    ):
        reasons.append("noise")
    if row.get("clipping"):
        reasons.append("clipping")
    for key in ("alignment", "duplicate", "phonemes"):
        if key in row.get("failures", []):
            reasons.append(key)
    for key in (
        "speaker_purity",
        "speaker_sim",
        "music",
        "effects",
        "reverb",
        "overlap",
        "lead_ms",
        "trail_ms",
        "snr_db",
        "bandwidth_hz",
        "clipping",
        "speaker_confirmed",
    ):
        if row.get(key) is None and not (pooled and key=="speaker_confirmed"):
            review.append("missing_" + key)
    if row.get("speaker_confirmed") is False and not pooled:
        review.append("identity_pending")
    for key in ("lead_ms", "trail_ms"):
        if row.get(key) is not None and not q[key][0] <= row[key] <= q[key][1]:
            review.append(key + "_target")
    if row.get("max_pause_s", 0) > q["max_pause_s"]:
        review.append("split_at_pause")
    return reasons, review
