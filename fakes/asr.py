"""Speech to text, for missing transcripts and for checking what the clones really said."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

MODEL = "openai/whisper-base.en"  # Apache-2.0
REVISION = "911407f4214e0e1d82085af863093ec0b66f9cd6"


class Transcriber:
    def __init__(self):
        from transformers import pipeline
        from utils.runtime import get_device
        self.pipe = pipeline("automatic-speech-recognition", model=MODEL, revision=REVISION,
                             device=get_device("auto"))

    def __call__(self, wave: np.ndarray, sample_rate: int = 16000) -> str:
        return self.pipe({"raw": wave, "sampling_rate": sample_rate})["text"].strip()


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower().replace("'", ""))


def word_match(expected: str, heard: str) -> float:
    """0-1: how much of the two word sequences agree."""
    return SequenceMatcher(None, words(expected), words(heard), autojunk=False).ratio()
