"""Base interfaces and shared audio/text helpers for TTS providers."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

MEDIA_TYPES: dict[str, str] = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "pcm": "audio/pcm",
}

_FFMPEG_FORMAT_ARGS: dict[str, list[str]] = {
    "mp3": ["-f", "mp3", "-acodec", "libmp3lame", "-q:a", "2"],
    "wav": ["-f", "wav", "-acodec", "pcm_s16le"],
    "opus": ["-f", "ogg", "-acodec", "libopus", "-b:a", "48k"],
    "flac": ["-f", "flac", "-acodec", "flac"],
    "aac": ["-f", "adts", "-acodec", "aac", "-b:a", "128k"],
    "pcm": ["-f", "s16le", "-acodec", "pcm_s16le", "-ar", "24000", "-ac", "1"],
}


@dataclass(slots=True)
class TTSVoice:
    id: str
    name: str
    provider: str
    language: str
    gender: str = "neutral"
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TTSResult:
    audio_bytes: bytes
    media_type: str
    format: str
    provider: str
    voice: str
    latency_ms: int = 0


class BaseTTSProvider(ABC):
    name: str
    label: str
    description: str = ""
    kind: str = "cloud"
    install_hint: str | None = None

    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, reason_if_unavailable)."""
        return True, None

    @abstractmethod
    async def list_voices(self) -> list[TTSVoice]:
        """Return available voices for this TTS provider."""

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        """Synthesize text into audio bytes."""


def _transcode_sync(
    audio_bytes: bytes,
    source_format: str,
    target_format: str,
    timeout_seconds: float = 120.0,
) -> bytes:
    src = source_format.lower().strip()
    dst = target_format.lower().strip()
    if dst not in _FFMPEG_FORMAT_ARGS:
        raise ValueError(
            f"Unsupported TTS response_format '{target_format}'. "
            f"Supported: {', '.join(MEDIA_TYPES)}"
        )
    if src == dst:
        return audio_bytes

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Transcoding TTS output from '{src}' to '{dst}' requires 'ffmpeg' in PATH."
        )

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        src,
        "-i",
        "pipe:0",
        *_FFMPEG_FORMAT_ARGS[dst],
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=audio_bytes,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ffmpeg TTS transcoding timed out after {timeout_seconds:.0f}s.") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to launch ffmpeg for TTS transcoding: {exc}") from exc

    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg TTS transcoding failed ({src} -> {dst}): {err or proc.returncode}")
    return proc.stdout


async def transcode_audio(
    audio_bytes: bytes,
    source_format: str,
    target_format: str,
    timeout_seconds: float = 120.0,
) -> bytes:
    """Transcode audio bytes between formats via ffmpeg (no-op when formats match)."""
    if source_format.lower().strip() == target_format.lower().strip():
        return audio_bytes
    return await asyncio.to_thread(
        _transcode_sync,
        audio_bytes,
        source_format,
        target_format,
        timeout_seconds,
    )


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n；;])")


def split_text_for_tts(text: str, max_chars: int = 180) -> list[str]:
    """Split long text into <= max_chars chunks along natural punctuation boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for part in raw_parts:
        if len(part) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            # Hard-split oversized sentence on commas/spaces or fixed width
            sub_parts = [s.strip() for s in re.split(r"(?<=[，,、\s])", part) if s.strip()]
            sub_buf = ""
            for sp in sub_parts:
                if len(sp) > max_chars:
                    if sub_buf:
                        chunks.append(sub_buf)
                        sub_buf = ""
                    for i in range(0, len(sp), max_chars):
                        chunks.append(sp[i : i + max_chars])
                elif len(sub_buf) + len(sp) <= max_chars:
                    sub_buf += sp
                else:
                    if sub_buf:
                        chunks.append(sub_buf)
                    sub_buf = sp
            if sub_buf:
                chunks.append(sub_buf)
        elif len(buf) + len(part) <= max_chars:
            buf += part
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)
    return chunks
