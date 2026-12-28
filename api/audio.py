"""Check and decode an uploaded clip, entirely in memory."""

from __future__ import annotations

import io

import av
import numpy as np

from data.audio import resample

MAX_SECONDS = 20
GRACE_SECONDS = 1  # recorders rarely stop on the exact sample
ACCEPTED = "WAV, MP3, M4A or WebM"


class UnsupportedAudio(ValueError):
    """The bytes are not one of the accepted formats, or cannot be decoded."""


class ClipTooLong(ValueError):
    pass


def sniff_container(data: bytes) -> str | None:
    """FFmpeg demuxer name from the file's first bytes. Names and MIME types can lie."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[4:8] == b"ftyp":
        return "mov"  # MP4 family, which includes M4A
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "matroska"  # includes WebM
    # MPEG audio frame: 11 sync bits, then a layer field that is not the reserved value
    # (which is what tells MP3 from raw AAC).
    if data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0
                              and data[1] & 0x06):
        return "mp3"
    return None


def decode_clip(data: bytes, sample_rate: int) -> np.ndarray:
    """Return mono float32 audio at ``sample_rate``.

    Decoding stops at the length limit, so a small file cannot expand without bound.
    """
    container_format = sniff_container(data)
    if container_format is None:
        raise UnsupportedAudio(f"That file type isn't supported. Please use {ACCEPTED}.")

    chunks: list[np.ndarray] = []
    seconds = 0.0
    try:
        # Naming the format keeps FFmpeg from trying its playlist and network demuxers.
        with av.open(io.BytesIO(data), format=container_format) as container:
            if not container.streams.audio:
                raise UnsupportedAudio("That file has no audio in it.")
            rate = container.streams.audio[0].rate
            to_float = av.AudioResampler(format="fltp")
            for frame in container.decode(audio=0):
                for part in to_float.resample(frame):
                    chunks.append(part.to_ndarray().mean(axis=0))
                    seconds += part.samples / rate
                if seconds > MAX_SECONDS + GRACE_SECONDS:
                    raise ClipTooLong(f"That clip is too long. The limit is {MAX_SECONDS} seconds.")
    except (av.FFmpegError, ZeroDivisionError) as err:
        raise UnsupportedAudio("That file looks damaged and can't be read.") from err
    if not chunks:
        raise UnsupportedAudio("That file has no audio in it.")
    wave = np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)
    if not np.isfinite(wave).all():
        raise UnsupportedAudio("That file looks damaged and can't be read.")
    return resample(wave, rate, sample_rate)
