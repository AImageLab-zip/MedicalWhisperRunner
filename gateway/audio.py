"""Uploaded files to 16 kHz mono samples, and long audio to pieces cut at pauses. All in memory."""
import io

import av
import numpy as np

from . import config
from .errors import APIError

RATE = 16_000
MAX_PIECE, MIN_PIECE = 30.0, 18.0
"""Seconds. The model takes 35 at most; a cut is looked for in the quietest moment between the two."""


def decode(data: bytes) -> np.ndarray:
    """int16 samples at 16 kHz of any format FFmpeg reads."""
    bad = APIError(400, "The audio file could not be decoded. Supported formats: flac, mp3, mp4, mpeg, mpga, "
                        "m4a, ogg, wav, webm.", param="file", code="invalid_audio")
    parts, total = [], 0
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.audio:
                raise bad
            resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)

            def keep(frames) -> None:
                nonlocal total
                for frame in frames:
                    samples = frame.to_ndarray().reshape(-1)
                    parts.append(samples)
                    total += len(samples)
                if total > config.MAX_AUDIO_SECONDS * RATE:
                    raise APIError(400, f"The audio is longer than {config.MAX_AUDIO_SECONDS / 60:.0f} minutes.",
                                   param="file", code="audio_too_long")

            for packet in container.demux(audio=0):
                try:
                    frames = packet.decode()
                except av.error.InvalidDataError:   # a damaged packet: go on with the rest
                    continue
                for frame in frames:
                    keep(resampler.resample(frame))
            keep(resampler.resample(None))
    except (av.error.FFmpegError, ValueError, IndexError):
        raise bad from None
    if not total:
        raise bad
    return np.concatenate(parts)


def quietest(samples: np.ndarray, low: int, high: int) -> int:
    """The sample in [low, high) in the middle of the quietest 0.3 s."""
    step = RATE // 100
    window = samples[low:high]
    frames = len(window) // step
    if frames < 30:
        return high
    energy = np.square(window[:frames * step].astype(np.float32)).reshape(frames, step).mean(1)
    level = np.convolve(energy, np.ones(30) / 30, "valid")
    return low + (int(np.argmin(level)) + 15) * step


def split(samples: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Pieces with their start in seconds."""
    pieces, start = [], 0
    while len(samples) - start > MAX_PIECE * RATE:
        cut = quietest(samples, start + int(MIN_PIECE * RATE), start + int(MAX_PIECE * RATE))
        pieces.append((start / RATE, samples[start:cut]))
        start = cut
    pieces.append((start / RATE, samples[start:]))
    return pieces
