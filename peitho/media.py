from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sysconfig
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

from .manifest import VIDEO_FORMATS, file_signature
from .store import Passage, fingerprint

WHISPER_REPO = "Systran/faster-whisper-tiny"
WHISPER_REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"
TESSDATA_REVISION = "65727574dfcd264acbb0c3e07860e4e9e9b22185"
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


def windows_cuda() -> list:
    if os.name != "nt":
        return []
    base = Path(sysconfig.get_path("purelib")) / "nvidia"
    paths = [path for path in base.glob("*/bin") if path.is_dir()]
    for variable in ("PEITHO_CUDA_BIN", "CUDA_PATH"):
        if value := os.environ.get(variable):
            path = Path(value) / "bin" if variable == "CUDA_PATH" else Path(value)
            if path.is_dir() and path not in paths:
                paths.append(path)
    if paths:
        os.environ["PATH"] = os.pathsep.join(
            [*map(str, paths), os.environ.get("PATH", "")]
        )
    return [os.add_dll_directory(str(path.resolve())) for path in paths]


class LocalMedia:
    def __init__(self, models: Path):
        self.models = models
        self.whisper_path = Path(
            os.environ.get("PEITHO_WHISPER_MODEL", models / "whisper-tiny")
        ).resolve()
        self.tessdata = Path(
            os.environ.get("PEITHO_TESSDATA", models / "tessdata")
        ).resolve()
        self.ocr_languages = os.environ.get("PEITHO_OCR_LANGUAGES", "eng+por")
        self.device = os.environ.get("PEITHO_WHISPER_DEVICE", "cpu").lower()
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("PEITHO_WHISPER_DEVICE must be cpu or cuda")
        if not re.fullmatch(r"[a-z]{3}(\+[a-z]{3})*", self.ocr_languages):
            raise ValueError(
                "PEITHO_OCR_LANGUAGES must contain Tesseract language codes"
            )
        self.whisper = None
        self.whisper_revision = None
        self.dll_dirs: list = []

    def tesseract(self) -> Path:
        configured = os.environ.get("PEITHO_TESSERACT")
        candidates = [Path(configured)] if configured else []
        if not configured:
            if command := shutil.which("tesseract"):
                candidates.append(Path(command))
            for directory in (
                os.environ.get("LOCALAPPDATA"),
                os.environ.get("ProgramFiles"),
            ):
                if directory:
                    base = Path(directory)
                    candidates += [
                        base / "Programs/Tesseract-OCR/tesseract.exe",
                        base / "Tesseract-OCR/tesseract.exe",
                    ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise MediaError(
            "blocked",
            "ocr_setup_required",
            "Install Tesseract or set PEITHO_TESSERACT.",
        )

    def ocr_files(self) -> tuple[Path, list[Path]]:
        binary = self.tesseract()
        names = [
            f"{language}.traineddata" for language in self.ocr_languages.split("+")
        ]
        for root in (self.tessdata, binary.parent / "tessdata"):
            files = [root / name for name in names]
            if all(path.is_file() for path in files):
                return binary, files
        raise MediaError(
            "blocked",
            "ocr_setup_required",
            "Install the OCR languages with peitho prepare-media.",
        )

    def identity(self, kind: str) -> str:
        if kind == "video":
            if find_spec("faster_whisper") is None:
                raise MediaError(
                    "blocked",
                    "whisper_setup_required",
                    "Install the Peitho media dependencies.",
                )
            required = [
                self.whisper_path / name
                for name in ("model.bin", "config.json", "tokenizer.json")
            ]
            if not all(path.is_file() for path in required):
                raise MediaError(
                    "blocked",
                    "whisper_setup_required",
                    "Download a local model with peitho prepare-media.",
                )
            return "whisper-v1:" + fingerprint(self.device, *map(revision, required))
        if find_spec("PIL") is None:
            raise MediaError(
                "blocked",
                "ocr_setup_required",
                "Install the Peitho media dependencies.",
            )
        binary, files = self.ocr_files()
        return "tesseract-v1:" + fingerprint(
            self.ocr_languages, *map(revision, [binary, *files])
        )

    def capabilities(self) -> dict:
        results = {}
        for key, kind in (("transcription", "video"), ("ocr", "image")):
            try:
                self.identity(kind)
            except (MediaError, OSError) as error:
                results[key] = {"available": False, "message": str(error)}
            else:
                results[key] = {"available": True, "message": None}
        return {
            **results,
            "device": self.device,
            "ocr_languages": self.ocr_languages.split("+"),
        }

    def extract(
        self, kind: str, path: Path, engine: str, slide: int | None, interrupted
    ) -> Extraction:
        if kind == "image":
            return self.read_image(path, slide)
        return self.transcribe(path, engine, slide, interrupted)

    def read_image(self, path: Path, slide: int | None) -> Extraction:
        from PIL import Image

        binary, files = self.ocr_files()
        try:
            with Image.open(path) as image:
                if image.width * image.height > 40_000_000:
                    raise MediaError(
                        "failed", "image_too_large", "Image exceeds the pixel budget."
                    )
                image.verify()
        # Pillow reports a damaged PNG chunk as SyntaxError.
        except (
            OSError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
        ) as error:
            raise MediaError(
                "failed", "invalid_image", "Could not decode this image."
            ) from error
        try:
            ocr_environment = {
                name: value
                for name, value in os.environ.items()
                if not name.startswith("PEITHO_")
            }
            result = subprocess.run(
                [
                    str(binary),
                    str(path),
                    "stdout",
                    "--tessdata-dir",
                    str(files[0].parent),
                    "-l",
                    self.ocr_languages,
                    "--psm",
                    "11",
                ],
                check=False,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=45,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env={**ocr_environment, "OMP_THREAD_LIMIT": "2"},
            )
        except subprocess.TimeoutExpired as error:
            raise MediaError(
                "failed", "ocr_timeout", "OCR exceeded its time budget."
            ) from error
        if result.returncode:
            raise MediaError(
                "failed", "ocr_failed", "Tesseract could not read this image."
            )
        text = result.stdout.strip()
        passages = [Passage("ocr", text, slide=slide)] if text else []
        return Extraction("recognized" if passages else "no_text", passages)

    def transcribe(
        self, path: Path, engine: str, slide: int | None, interrupted
    ) -> Extraction:
        from av.error import FFmpegError

        if self.whisper_revision != engine:
            self.whisper = None
            self.whisper_revision = None
            if self.device == "cuda" and not self.dll_dirs:
                self.dll_dirs = windows_cuda()
            try:
                from faster_whisper import WhisperModel

                self.whisper = WhisperModel(
                    str(self.whisper_path),
                    device=self.device,
                    local_files_only=True,
                    compute_type="int8" if self.device == "cpu" else "float16",
                    cpu_threads=min(4, os.cpu_count() or 1),
                )
            except (ImportError, RuntimeError, ValueError, OSError) as error:
                raise MediaError(
                    "blocked",
                    "whisper_runtime_unavailable",
                    "Local Whisper could not start. Check model files and the selected device.",
                ) from error
            self.whisper_revision = engine
        passages = []
        duration_ms = 0
        try:
            for offset_ms, audio in audio_windows(path, interrupted):
                duration_ms = offset_ms + round(len(audio) * 1000 / SAMPLE_RATE)
                segments, info = self.whisper.transcribe(
                    audio, beam_size=3, vad_filter=True
                )
                for segment in segments:
                    if interrupted():
                        raise MediaInterrupted()
                    text = segment.text.strip()
                    if text:
                        start = min(
                            duration_ms, offset_ms + max(0, round(segment.start * 1000))
                        )
                        end = min(
                            duration_ms, offset_ms + max(0, round(segment.end * 1000))
                        )
                        passages.append(
                            Passage(
                                "transcript",
                                text,
                                start,
                                max(start, end),
                                slide,
                                info.language,
                                info.language_probability,
                            )
                        )
        except FFmpegError as error:
            raise MediaError(
                "failed", "invalid_audio", "Could not decode the video or audio."
            ) from error
        except (RuntimeError, OSError) as error:
            if re.search(r"cuda|cudnn|cublas|library.*dll", str(error), re.IGNORECASE):
                raise MediaError(
                    "blocked",
                    "whisper_runtime_unavailable",
                    "CUDA is unavailable. Check the NVIDIA runtime or use CPU mode.",
                ) from error
            raise MediaError(
                "failed",
                "transcription_failed",
                "Whisper could not process this audio.",
            ) from error
        main_passage = max(
            passages,
            key=lambda passage: passage.end_ms - passage.start_ms,
            default=None,
        )
        return Extraction(
            "transcribed" if passages else "no_speech",
            passages,
            duration_ms,
            main_passage.language if main_passage else None,
            main_passage.confidence if main_passage else None,
        )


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


def prepare_media(models: Path, *, ocr_only: bool = False) -> None:
    if not ocr_only:
        from huggingface_hub import snapshot_download

        snapshot_download(
            WHISPER_REPO,
            revision=WHISPER_REVISION,
            token=False,
            local_dir=models / "whisper-tiny",
            allow_patterns=[
                "model.bin",
                "config.json",
                "tokenizer.json",
                "vocabulary.*",
            ],
        )
    target = models / "tessdata"
    target.mkdir(parents=True, exist_ok=True)
    for language in ("eng", "por"):
        name = f"{language}.traineddata"
        output = target / name
        if output.is_file():
            continue
        url = f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/{TESSDATA_REVISION}/{name}"
        with urlopen(url, timeout=30) as response:
            data = response.read(20 * 1024**2 + 1)
        if not 1_000_000 <= len(data) <= 20 * 1024**2:
            raise ValueError(f"unexpected OCR language data size for {language}")
        pending = output.with_suffix(".part")
        pending.write_bytes(data)
        pending.replace(output)
