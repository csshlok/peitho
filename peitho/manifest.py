from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path, PureWindowsPath
from typing import Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

LEGACY_LIMIT = 32 * 1024 * 1024
MANIFEST_LIMIT = 2 * 1024 * 1024 * 1024
LINE_LIMIT = 2 * 1024 * 1024
VIDEO_FORMATS = {
    ".mp4": "mov",
    ".mov": "mov",
    ".m4v": "mov",
    ".m4a": "mov",
    ".webm": "matroska",
    ".mkv": "matroska",
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".flac": "flac",
    ".aac": "aac",
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp"}


def creator_handle(value: str) -> str:
    handle = value.strip().removeprefix("@").lower()
    if not re.fullmatch(r"[a-z0-9_.]{1,30}", handle):
        raise ValueError("creator must be an Instagram-style handle")
    return handle


def source_text(value: str) -> str:
    if "\x00" in value or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise ValueError("text must contain valid Unicode and no NUL characters")
    return value.strip()


class Header(BaseModel):
    schema_version: Literal[1] = 1
    creator: str

    _handle = field_validator("creator")(creator_handle)


class Transcript(BaseModel):
    start_ms: int = Field(strict=True, ge=0, le=2**63 - 1)
    end_ms: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    text: str = Field(min_length=1, max_length=100_000)
    language: str | None = Field(
        default=None, pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$", max_length=35
    )

    @model_validator(mode="after")
    def validate_segment(self) -> Transcript:
        self.text = source_text(self.text)
        if not self.text or (self.end_ms is not None and self.end_ms < self.start_ms):
            raise ValueError("transcript requires text and an ordered time range")
        return self


class Attachment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["video", "image"]
    path: str | None = Field(default=None, min_length=1, max_length=1024)
    slide: int | None = Field(default=None, strict=True, ge=1, le=100)

    @model_validator(mode="after")
    def validate_path(self) -> Attachment:
        if self.path is None:
            return self
        path = PureWindowsPath(source_text(self.path))
        if (
            path.drive
            or path.root
            or ".." in path.parts
            or any(":" in part for part in path.parts)
        ):
            raise ValueError("media path must stay within the manifest directory")
        suffixes = VIDEO_FORMATS if self.kind == "video" else IMAGE_SUFFIXES
        if path.suffix.lower() not in suffixes:
            raise ValueError(f"unsupported {self.kind} file extension")
        self.path = path.as_posix()
        return self


class Post(BaseModel):
    id: str = Field(min_length=1, max_length=512)
    published_on: date
    permalink: str = Field(max_length=4096)
    post_type: Literal["text", "image", "video", "reel", "carousel"] | None = None
    caption: str = Field(default="", max_length=200_000)
    paid_partnership: StrictBool | str = False
    transcript: list[Transcript] = Field(default_factory=list, max_length=20_000)
    media: list[Attachment] = Field(default_factory=list, max_length=100)

    _clean = field_validator("id", "caption")(source_text)

    @field_validator("paid_partnership")
    @classmethod
    def validate_partnership(cls, value):
        if isinstance(value, str):
            value = source_text(value)
            if not 1 <= len(value) <= 120:
                raise ValueError(
                    "paid_partnership must name a partner with 1 to 120 characters"
                )
        return value

    @field_validator("permalink")
    @classmethod
    def validate_permalink(cls, value: str) -> str:
        value = source_text(value)
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or any(c.isspace() for c in value)
        ):
            raise ValueError("permalink must be an HTTPS URL without credentials")
        return value

    @model_validator(mode="after")
    def complete_media(self) -> Post:
        if not self.id:
            raise ValueError("post id must be nonempty")
        if (
            self.post_type in {"video", "reel"}
            and not self.transcript
            and not any(media.kind == "video" for media in self.media)
        ):
            self.media.append(Attachment(kind="video"))
        if self.post_type == "image" and not self.media:
            self.media.append(Attachment(kind="image"))
        if self.media:
            used_slides = set()
            for index, media in enumerate(self.media, 1):
                if self.post_type == "carousel":
                    media.slide = media.slide or index
                if media.slide is None:
                    continue
                if media.slide in used_slides:
                    raise ValueError("carousel slide numbers must be unique")
                used_slides.add(media.slide)
        return self


def media_path(root: Path, relative: str) -> Path:
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError("media path resolves outside the manifest directory")
    return resolved


def file_signature(stream) -> tuple[int, int]:
    info = os.fstat(stream.fileno())
    return info.st_size, info.st_mtime_ns


def prepare_snapshot(source: Path, target: Path, interrupted) -> bool:
    """Freeze the manifest bytes once so byte-offset checkpoints survive restarts."""
    if target.is_file():
        return True
    pending = target.with_suffix(".part")
    with source.open("rb") as original, pending.open("wb") as output:
        signature = file_signature(original)
        if source.suffix.lower() == ".json":
            data = original.read(LEGACY_LIMIT + 1)
            if len(data) > LEGACY_LIMIT:
                raise ValueError(
                    "JSON manifest exceeds 32 MiB. Use JSON Lines for large archives"
                )
            payload = json.loads(data.decode("utf-8-sig"))
            if not isinstance(payload, dict) or not isinstance(
                payload.get("posts"), list
            ):
                raise ValueError(
                    "JSON manifest must contain a creator and a posts list"
                )
            header = Header.model_validate(payload)
            output.write(header.model_dump_json().encode("utf-8") + b"\n")
            for post in payload["posts"]:
                if interrupted():
                    return False
                output.write(
                    json.dumps(post, ensure_ascii=True, separators=(",", ":")).encode()
                    + b"\n"
                )
        else:
            if signature[0] > MANIFEST_LIMIT:
                raise ValueError("JSON Lines manifest exceeds 2 GiB")
            remaining = MANIFEST_LIMIT
            while block := original.read(1024 * 1024):
                if interrupted():
                    return False
                remaining -= len(block)
                if remaining < 0:
                    raise ValueError("JSON Lines manifest exceeds 2 GiB")
                output.write(block)
        if file_signature(original) != signature:
            raise ValueError(
                "manifest changed while Peitho was reading it. Import it again"
            )
    pending.replace(target)
    return True


def read_batch(snapshot: Path, root: Path, offset: int, number: int, batch_size: int):
    posts: list[Post] = []
    with snapshot.open("rb") as stream:
        header = Header.model_validate_json(
            stream.readline(LINE_LIMIT + 1).removeprefix(b"\xef\xbb\xbf")
        )
        if offset:
            stream.seek(offset)
        input_bytes = 0
        for index in range(batch_size):
            line = stream.readline(LINE_LIMIT + 1)
            if not line:
                break
            if len(line) > LINE_LIMIT:
                raise ValueError(
                    f"post {number + index + 1} exceeds the 2 MiB input limit"
                )
            if not line.strip():
                continue
            try:
                post = Post.model_validate_json(line)
                for item in post.media:
                    if item.path:
                        media_path(root, item.path)
            except (ValueError, OSError) as error:
                detail = validation_message(error)
                raise ValueError(f"post {number + index + 1}: {detail}") from error
            posts.append(post)
            input_bytes += len(line)
            if input_bytes >= 4 * 1024 * 1024:
                break
        finished = not stream.peek(1)
        return header.creator, posts, stream.tell(), finished


def validation_message(error: Exception) -> str:
    if isinstance(error, ValidationError):
        detail = error.errors(include_url=False, include_input=False)[0]
        location = ".".join(map(str, detail["loc"]))
        return f"{location}: {detail['msg']}" if location else detail["msg"]
    return str(error)
