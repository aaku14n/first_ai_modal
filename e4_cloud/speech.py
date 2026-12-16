"""Transcribe on the same GPU and model for all source and reference checks."""

from pathlib import Path

import torch
from faster_whisper import WhisperModel


from flat_rasa.e4_benchmark import BASE, score
from flat_rasa.e4_whisper import RUN, whisper

from .store import digest


def model():
    assert torch.cuda.is_available()
    repo = Path("asr")
    assert digest(repo / "model.bin") == "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"
    return WhisperModel(str(repo), device="cuda", compute_type="float16", local_files_only=True)


if __name__ == "__main__":
    asr = model()
    whisper(asr, RUN / "raw")
    score(BASE, asr)
