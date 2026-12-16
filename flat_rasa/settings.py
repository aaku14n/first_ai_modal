"""Keep outputs isolated by batch size while retaining the existing batch-16 run."""

import os
from pathlib import Path

BATCH = int(os.getenv("RASA_BATCH_SIZE", "16"))
if BATCH not in (8, 16):
    raise ValueError("Supported Rasa batch sizes are 8 and 16")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / f"artifacts/clean-tts/rasa-flat{BATCH}"
PORT = 8802 if BATCH == 8 else 8801

WORD_GUIDE = os.getenv("RASA_WORD_GUIDE", "0") == "1"
if WORD_GUIDE:
    if BATCH != 8:
        raise ValueError("Use batch 8 for the paired word-guidance experiment")
    OUT = ROOT / "artifacts/clean-tts/rasa-word8"
    PORT = 8803

PHONE_GUIDE = os.getenv("RASA_PHONE_GUIDE", "0") == "1"
GUIDED = WORD_GUIDE or PHONE_GUIDE
if PHONE_GUIDE:
    if WORD_GUIDE or BATCH != 8:
        raise ValueError("Use only phoneme guidance and batch 8 for the paired experiment")
    OUT = ROOT / "artifacts/clean-tts/rasa-phone8"
    PORT = int(os.getenv("RASA_HEATMAP_PORT", "8804"))

WIKI_ONLY = os.getenv("RASA_WIKI_ONLY", "0") == "1"
if WIKI_ONLY:
    if not PHONE_GUIDE:
        raise ValueError("Use phone guidance for the Wikipedia-only comparison")
    OUT = ROOT / "artifacts/clean-tts/rasa-wiki8"

LR_DECAY = os.getenv("RASA_LR_DECAY", "0") == "1"
if LR_DECAY:
    if not WIKI_ONLY:
        raise ValueError("The decay comparison uses the Wikipedia-only baseline")
    OUT = ROOT / "artifacts/clean-tts/rasa-wiki8-decay"
