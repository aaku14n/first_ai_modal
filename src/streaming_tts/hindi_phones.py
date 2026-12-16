"""Versioned Hindi eSpeak NG phonemes. Words stay intact for the Mimi word clock."""
import ctypes as ct
from functools import lru_cache
import re
from threading import RLock
import unicodedata

_lock = RLock()

@lru_cache(maxsize=1)
def _engine():
    import espeakng_loader
    lib = espeakng_loader.load_library()
    if lib is None or lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0x8000) <= 0:
        raise RuntimeError("Cannot load the Hindi phoneme backend")
    if lib.espeak_SetVoiceByName(b"hi"):
        raise RuntimeError("Hindi voice unavailable")
    lib.espeak_TextToPhonemes.argtypes = [ct.POINTER(ct.c_char_p),ct.c_int,ct.c_int]
    lib.espeak_TextToPhonemes.restype = ct.c_char_p
    return lib

@lru_cache(maxsize=16384)
def phones(word):
    word = unicodedata.normalize("NFC", word).strip("।॥?!.,:;\"“”‘’()")
    if word == "18":
        word = "अठारह"
    if not re.fullmatch(r"[ऀ-ॣॱ-ॿ]+", word):
        raise ValueError(f"Normalize Hindi word before phonemizing it: {word!r}")
    with _lock:
        buf = ct.c_char_p(word.encode())
        raw = _engine().espeak_TextToPhonemes(ct.byref(buf), 1, 2 | (124 << 8))
        if not raw or buf.value:
            raise ValueError(f"Partial pronunciation for {word!r}")
        result = tuple(re.sub("[ˈˌ]", "", p) for p in re.split(r"[|\s]+", raw.decode().strip()) if p)
    if not all(result) or not result:
        raise ValueError(f"No pronunciation for {word!r}")
    return result
