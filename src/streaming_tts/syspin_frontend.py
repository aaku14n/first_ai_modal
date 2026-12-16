"""Convert normalized Hindi to SYSPIN units without modifying the RASA frontend."""

import re

from .hindi_phones import phones
from .text_frontend import flat_phones

# eSpeak emits a flap and some geminates with different symbol spellings.
ALIASES = {"r.": "ɽ", "ɖɖ": "ɖː", "ʈʈ": "ʈː", "cʰcʰ": "cʰː"}


def normalized_text(text):
    return " ".join(re.sub("[-']", " ", text).split())


def runtime(text):
    seq = flat_phones(normalized_text(text), phones)
    if not seq:
        raise ValueError("Expected spoken Hindi text")
    return [ALIASES.get(p, p) for p in seq]


def encode(text, vocab):
    """Use the checkpoint vocabulary verbatim. Never silently drop unknown phones."""
    if vocab.get(" ") != 1:
        raise ValueError("SYSPIN requires the space ID to be 1")
    result = []
    for symbol in runtime(text):
        if symbol not in vocab:
            raise ValueError(f"Unsupported SYSPIN phone {symbol!r}")
        result.append(vocab[symbol])
    return result
