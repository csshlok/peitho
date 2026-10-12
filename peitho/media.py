from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .manifest import VIDEO_FORMATS, file_signature
from .store import Passage

VIDEO_LIMIT = 2 * 1024**3
IMAGE_LIMIT = 32 * 1024**2
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 180
MAX_AUDIO_SECONDS = 2 * 60 * 60


class MediaError(Exception):
    def __init__(self, status: str, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


class MediaInterrupted(Exception):
    pass


@dataclass(frozen=True)
class Extraction:
    status: str
    passages: list[Passage]
    duration_ms: int | None = None
    language: str | None = None
    confidence: float | None = None


def stage_media(source: Path, target: Path, kind: str, interrupted) -> str:
    limit = VIDEO_LIMIT if kind == "video" else IMAGE_LIMIT
    digest = hashlib.sha256()
    size = 0
    if source.stat().st_size > limit:
        raise MediaError(
            "failed", "media_too_large", "Media exceeds the configured file budget."
        )
    with source.open("rb") as original, target.open("xb") as staged:
        signature = file_signature(original)
        while block := original.read(1024 * 1024):
            if interrupted():
                raise MediaInterrupted()
            size += len(block)
            if size > limit:
                raise MediaError(
                    "failed",
                    "media_too_large",
                    "Media exceeds the configured file budget.",
                )
            digest.update(block)
            staged.write(block)
        if file_signature(original) != signature:
            raise MediaError(
                "failed",
                "media_changed",
                "The attachment changed during import. Reimport the bundle.",
            )
    return digest.hexdigest()


@lru_cache(maxsize=32)
def file_digest(path: Path, size: int, modified_ns: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def revision(path: Path) -> str:
    stat = path.stat()
    return file_digest(path, stat.st_size, stat.st_mtime_ns)


def audio_windows(path: Path, interrupted):
    import av
    import numpy as np

    with av.open(
        str(path),
        mode="r",
        format=VIDEO_FORMATS[path.suffix],
        options={"protocol_whitelist": "file"},
    ) as container:
        if not container.streams.audio:
            return
        stream = container.streams.audio[0]
        origin_ms = max(
            0,
            round(
                1000 * float((stream.start_time or 0) * stream.time_base)
                - (container.start_time or 0) / 1000
            ),
        )
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        window = np.empty(SAMPLE_RATE * WINDOW_SECONDS, dtype=np.float32)
        written = 0
        filled = 0

        def chunks(frames):
            for frame in frames:
                for converted in resampler.resample(frame):
                    yield converted.to_ndarray().ravel()
            for converted in resampler.resample(None):
                yield converted.to_ndarray().ravel()

        for samples in chunks(container.decode(stream)):
            if interrupted():
                raise MediaInterrupted()
            if written + filled + len(samples) > MAX_AUDIO_SECONDS * SAMPLE_RATE:
                raise MediaError(
                    "failed",
                    "audio_too_long",
                    "Audio exceeds the two-hour processing budget.",
                )
            while len(samples):
                count = min(len(window) - filled, len(samples))
                window[filled : filled + count] = samples[:count]
                samples = samples[count:]
                filled += count
                if filled == len(window):
                    yield origin_ms + round(written * 1000 / SAMPLE_RATE), window
                    written += filled
                    filled = 0
        if filled:
            yield origin_ms + round(written * 1000 / SAMPLE_RATE), window[:filled]
