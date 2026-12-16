"""Shared punctuation for both offline and streaming inputs."""

import re
from difflib import SequenceMatcher
from functools import lru_cache

WORD = r"[a-zA-Z0-9ऀ-ॣ०-ॿ]+"
LEX = re.compile(WORD + r"|\.{3,}|[^\s]")
MAP = {
    **dict.fromkeys("।॥|", "।"),
    **dict.fromkeys("?¿؟？﹖‽⁇⁈⁉՞", "?"),
    **dict.fromkeys("!！﹗", "!"),
    **dict.fromkeys(",，،;:；：…", ","),
}


def parse(text):
    words, marks, dots = [], {}, []
    seq = LEX.findall(text)
    last = max((i for i, w in enumerate(seq) if re.fullmatch(WORD, w)), default=-1)
    for i, w in enumerate(seq):
        if re.fullmatch(WORD, w):
            words.append(w)
            continue
        if not words:
            continue
        mark = MAP.get(w)
        if w in ("—", "–") and i < last:
            mark = ","
        if w.startswith("."):
            if len(w) >= 3:
                mark = ","
            elif i < last or (i >= 2 and seq[i - 2] == "." and len(seq[i - 1]) <= 4):
                dots.append(len(words) - 1)
            else:
                mark = "।"
        if mark:
            j = len(words) - 1
            prior = marks.get(j)
            if prior is None or "?!।,".index(mark) < "?!।,".index(prior):
                marks[j] = mark
    if not words:
        raise ValueError("Empty sentence")
    return words, marks, dots


@lru_cache(maxsize=65536)
def pronounce(word):
    from streaming_tts.syspin_frontend import runtime

    return tuple(runtime(word)[:-1])


def map_marks(words, marks, groups):
    # Extra eSpeak groups can spell out a single out-of-dictionary word.
    # Only accept an internal mark anchored by a matching word on either side.
    if len(words) == len(groups):
        return marks
    given = [tuple(g) for g in groups]
    expected = [pronounce(w) for w in words]
    anchors = {
        i + u: j + u
        for i, j, n in SequenceMatcher(None, expected, given, autojunk=False).get_matching_blocks()
        for u in range(n)
    }
    out = {}
    for i, m in marks.items():
        if i == len(words) - 1:
            j = len(groups) - 1
        else:
            left = anchors.get(i)
            right = anchors.get(i + 1)
            choices = {k for k in (left, None if right is None else right - 1) if k is not None}
            if len(choices) != 1:
                raise ValueError(f"Ambiguous boundary after word {i + 1}")
            j = choices.pop()
        if j in out or j < 0 or j >= len(groups):
            raise ValueError("Invalid mark mapping")
        out[j] = m
    return out


def tokenize(text, vocab, groups=None, *, ends=None, gaps=(), terminal=True):
    words, raw, dots = parse(text)
    if groups is None:
        groups = [pronounce(w) for w in words]
    marks = dict(map_marks(words, raw, groups))
    original = set(marks)
    visible = dict(raw)
    if ends is not None:
        count = 0
        for j, group in enumerate(groups[:-1]):
            count += len(group)
            if j in marks or not any(b - a >= 3600 and a <= ends[count - 1] <= b for a, b in gaps):
                continue
            if len(words) == len(groups):
                i = j
            else:
                # Never infer punctuation inside a single expanded word.
                candidates = []
                for i0 in range(len(words) - 1):
                    try:
                        if j in map_marks(words, {i0: ","}, groups):
                            candidates.append(i0)
                    except ValueError:
                        pass
                if len(candidates) != 1:
                    continue
                i = candidates[0]
            if i not in visible:
                visible[i] = marks[j] = ","
    if terminal and len(groups) - 1 not in marks:
        visible[len(words) - 1] = marks[len(groups) - 1] = "।"
    added = set(marks) - original
    ids = []
    annotations = []
    n = 0
    for j, word in enumerate(groups):
        ids.extend(vocab[p] for p in word)
        n += len(word)
        if j in marks:
            annotations.append(
                dict(
                    word=j,
                    after_phone=n,
                    column=len(ids),
                    token=marks[j],
                    source="original" if j in original else "added_from_gaps",
                )
            )
            ids.append(vocab[marks[j]])
        ids.append(1)
    normalized = " ".join(w + ("." if i in dots else "") + visible.get(i, "") for i, w in enumerate(words))
    return dict(
        text_original=text,
        text_punct=normalized,
        punct_source="mixed" if added and original else "added_from_gaps" if added else "original",
        marks=annotations,
        report_dots=dots,
        phone_ids=ids,
        sentence_type={"?": 1, "!": 2}.get(raw.get(len(words) - 1), 0),
        style_id=0,
        expanded_word_groups=len(groups) != len(words),
    )


def encode(text, vocab):
    return tokenize(text, vocab)["phone_ids"]
