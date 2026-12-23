"""Audio degradations that imitate what a phone call does to speech.

Each one maps (waveform, sample_rate, rng) to a waveform of the same length and
timing, so a degraded clip differs from the clean one only in quality. Codecs are
real encoders run in memory through libsndfile, not approximations.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from data.audio import resample

# name -> (codec sample rate, soundfile write options)
CODECS = {
    "g711_alaw": (8000, {"format": "WAV", "subtype": "ALAW"}),    # landline, 64 kbps
    "gsm": (8000, {"format": "WAV", "subtype": "GSM610"}),        # 2G mobile, 13 kbps
    "mp3": (16000, {"format": "MP3", "subtype": "MPEG_LAYER_III",  # 8 kbps
                    "bitrate_mode": "CONSTANT", "compression_level": 0.99}),
    "opus": (16000, {"format": "OGG", "subtype": "OPUS",           # internet call
                     "compression_level": 0.99}),
}


def _match_length(wave: np.ndarray, length: int) -> np.ndarray:
    """Trim or zero-pad the few samples a codec or resampler adds or drops."""
    return np.pad(wave[:length], (0, max(0, length - len(wave)))).astype(np.float32)


@dataclass(frozen=True)
class Resample:
    """Down and back up: removes everything above rate/2."""
    rate: int = 8000

    def __call__(self, wave, sample_rate, rng):
        narrow = resample(wave, sample_rate, self.rate)
        return _match_length(resample(narrow, self.rate, sample_rate), len(wave))


@dataclass(frozen=True)
class Noise:
    """Additive noise at a fixed SNR. ``pink`` has the low-frequency tilt of room noise."""
    snr_db: float
    color: str = "pink"

    def __call__(self, wave, sample_rate, rng):
        noise = rng.standard_normal(len(wave))
        if self.color == "pink":
            spectrum = np.fft.rfft(noise)
            spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
            spectrum[0] = 0
            noise = np.fft.irfft(spectrum, len(wave))
        elif self.color != "white":
            raise ValueError(f"Unknown noise color {self.color!r}")
        scale = np.sqrt(np.mean(wave**2) / (np.mean(noise**2) * 10 ** (self.snr_db / 10)))
        return (wave + scale * noise).astype(np.float32)


@dataclass(frozen=True)
class Codec:
    """Encode and decode with a real lossy codec."""
    codec: str

    def __post_init__(self):
        if self.codec not in CODECS:
            raise ValueError(f"Unknown codec {self.codec!r}; available: {sorted(CODECS)}")

    def __call__(self, wave, sample_rate, rng):
        rate, options = CODECS[self.codec]
        signal = resample(wave, sample_rate, rate)
        peak = float(np.abs(signal).max())
        if peak > 1:  # avoid clipping, which would be a second degradation
            signal = signal / peak
        buffer = io.BytesIO()
        sf.write(buffer, signal, rate, **options)
        buffer.seek(0)
        decoded, _ = sf.read(buffer, dtype="float32")
        # MP3 at the lowest bitrate decodes with extra leading samples; align it.
        if len(decoded) > len(signal):
            decoded = decoded[_delay(signal, decoded):]
        if peak > 1:
            decoded = decoded * peak
        return _match_length(resample(decoded, rate, sample_rate), len(wave))


def _delay(reference: np.ndarray, decoded: np.ndarray) -> int:
    """Codec delay in samples, limited to the number of surplus samples."""
    n = 2 * max(len(reference), len(decoded))
    corr = np.fft.irfft(np.fft.rfft(decoded, n) * np.conj(np.fft.rfft(reference, n)), n)
    return int(np.argmax(corr[:len(decoded) - len(reference) + 1]))


@dataclass(frozen=True)
class Chain:
    """Apply several degradations in order."""
    steps: tuple

    def __call__(self, wave, sample_rate, rng):
        for step in self.steps:
            wave = step(wave, sample_rate, rng)
        return wave


TYPES = {"resample": Resample, "noise": Noise, "codec": Codec}


def build_degradation(steps: list[dict]) -> Chain:
    """Build from config, e.g. ``[{type: noise, snr_db: 15}, {type: codec, codec: gsm}]``."""
    built = []
    for step in steps:
        options = dict(step)
        built.append(TYPES[options.pop("type")](**options))
    return Chain(tuple(built))
