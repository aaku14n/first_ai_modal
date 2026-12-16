"""Explicit, checkpoint-bound text representations. No downloaded text model.

Unicode mode is normalized codepoints, NOT a phonemizer. It reduces the three
UTF-8 tokens per Hindi codepoint to one. A new vocabulary requires new weights.
Implement encode/vocab_size behind this interface for a separately vetted
phoneme/subword frontend; never silently change a saved checkpoint's vocabulary.
"""
import unicodedata


def flat_phones(text, pronounce):
    """Keep each IPA phone atomic and terminate every spoken word with a space."""
    result = []
    for word in text.split():
        tokens = pronounce(word)
        if not tokens or any(not isinstance(p, str) or not p or any(c.isspace() for c in p) for p in tokens):
            raise ValueError(f"Invalid pronunciation for {word!r}")
        result.extend(tokens)
        result.append(" ")
    return result

class TextFrontend:
    def __init__(self, mode='bytes', vocabulary=()):
        self.mode = mode
        self.vocabulary = tuple(vocabulary) or tuple(chr(i) for i in (*range(32, 127), *range(0x900, 0x980)))
        if len(set(self.vocabulary)) != len(self.vocabulary):
            raise ValueError('Duplicate vocabulary entries')
        self.lookup = {c: i + 1 for i, c in enumerate(self.vocabulary)}
        self.vocab_size = 257 if mode == 'bytes' else len(self.vocabulary) + 1

    def encode(self, text, byte_limit):
        if self.mode == 'hi_phones_flat_v1':
            if isinstance(text, str):
                from .hindi_phones import phones
                text = flat_phones(text, phones)
            if (not isinstance(text, (list, tuple)) or not text or
                    not all(isinstance(p, str) and p in self.lookup for p in text) or
                    text[0] == ' ' or text[-1] != ' ' or
                    any(a == b == ' ' for a, b in zip(text, text[1:]))):
                raise ValueError("Expected flat phone tokens with one space after each word")
            if len(''.join(text).encode('utf-8')) > byte_limit:
                raise ValueError("Phoneme sequence exceeds the configured UTF-8 byte limit")
            return [self.lookup[p] for p in text]
        text = unicodedata.normalize('NFC', text.strip())
        data = text.encode('utf-8')
        if not data or len(data) > byte_limit:
            raise ValueError('Text is empty or exceeds the configured UTF-8 byte limit')
        if self.mode == 'bytes': return [b + 1 for b in data]
        if self.mode == 'hi_phones_v1':
            from .hindi_phones import phones
            text = [token for w in text.split() if any(c.isalnum() for c in w) for token in phones(w)]
            if not text:
                raise ValueError("No Hindi pronunciation")
        missing = set(text) - self.lookup.keys()
        if missing: raise ValueError(f'Text contains characters outside the bound vocabulary: {sorted(missing)}')
        return [self.lookup[c] for c in text]

def build_frontend(mode, vocabulary=()):
    if mode not in ('bytes', 'unicode', 'hi_phones_v1', 'hi_phones_flat_v1'): raise ValueError('Unknown text frontend')
    if mode == 'hi_phones_flat_v1' and ' ' not in vocabulary:
        raise ValueError("Flat Hindi phonemes require a literal space in the vocabulary")
    if mode == 'hi_phones_v1' and not vocabulary: raise ValueError('Expected phoneme inventory')
    return TextFrontend(mode, vocabulary)
