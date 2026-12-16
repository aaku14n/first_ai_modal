"""Shared paths and checksum helper for the CTC feature pipeline."""
import hashlib

from phone_quality import PILOT
from phoneme_data import read, write

FINAL = PILOT.with_name("clean-edges-100") / "selected-98"
EXCLUDE = {"HIN_M_WIKI_01031", "HIN_M_WIKI_01029"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
