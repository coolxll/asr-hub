"""Audio normalization utilities: convert any audio/video to 16kHz 16-bit mono PCM."""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed little-endian PCM


class AudioConversionError(RuntimeError):
    """Raised when input audio cannot be decoded or normalized."""


@dataclass(slots=True)
class NormalizedAudio:
    pcm: bytes
    sample_rate: int = TARGET_SAMPLE_RATE
    channels: int = TARGET_CHANNELS
    sample_width: int = TARGET_SAMPLE_WIDTH

    @property
    def duration_seconds(self) -> float:
        bytes_per_sec = self.sample_rate * self.channels * self.sample_width
        return len(self.pcm) / bytes_per_sec if bytes_per_sec else 0.0

    def to_wav_bytes(self) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.sample_rate)
            wf.writeframes(self.pcm)
        return buf.getvalue()


def _try_native_wav(data: bytes) -> NormalizedAudio | None:
    """Fast path when input is already 16kHz 16-bit mono uncompressed WAV."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            if (
                wf.getcomptype() == "NONE"
                and wf.getnchannels() == TARGET_CHANNELS
                and wf.getsampwidth() == TARGET_SAMPLE_WIDTH
                and wf.getframerate() == TARGET_SAMPLE_RATE
            ):
                pcm = wf.readframes(wf.getnframes())
                return NormalizedAudio(pcm=pcm)
    except wave.Error:
        return None
    return None


def normalize_audio(
    data: bytes,
    filename: str | None = None,
    timeout_seconds: float = 300.0,
) -> NormalizedAudio:
    """Normalize arbitrary audio/video bytes to 16kHz 16-bit mono PCM."""
    if not data:
        raise AudioConversionError("Empty audio input.")

    native = _try_native_wav(data)
    if native is not None:
        if not native.pcm:
            raise AudioConversionError("WAV file contains no audio frames.")
        return native

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioConversionError(
            "Input is not 16kHz 16-bit mono WAV and 'ffmpeg' was not found in PATH. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' or 'apt install ffmpeg') to decode "
            "mp3/m4a/ogg/webm/mp4/non-16kHz audio."
        )

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        "-vn",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=data,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioConversionError(
            f"ffmpeg transcoding timed out after {timeout_seconds:.0f}s."
        ) from exc
    except OSError as exc:
        raise AudioConversionError(f"Failed to launch ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        hint = f" ({filename})" if filename else ""
        raise AudioConversionError(f"ffmpeg failed to decode audio{hint}: {err or proc.returncode}")

    if not proc.stdout:
        raise AudioConversionError("Decoded audio contains no PCM samples.")

    return NormalizedAudio(pcm=proc.stdout)


def _try_native_wav_file(path: Path) -> NormalizedAudio | None:
    """Fast path when a file on disk is already 16kHz 16-bit mono uncompressed WAV."""
    try:
        with path.open("rb") as fh:
            head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return None
        with wave.open(str(path), "rb") as wf:
            if (
                wf.getcomptype() == "NONE"
                and wf.getnchannels() == TARGET_CHANNELS
                and wf.getsampwidth() == TARGET_SAMPLE_WIDTH
                and wf.getframerate() == TARGET_SAMPLE_RATE
            ):
                pcm = wf.readframes(wf.getnframes())
                return NormalizedAudio(pcm=pcm)
    except (OSError, wave.Error):
        return None
    return None


def load_pcm_from_file(
    path: str | Path,
    timeout_seconds: float = 300.0,
) -> NormalizedAudio:
    """Decode an audio/video file directly from disk into 16kHz 16-bit mono PCM.

    Avoids holding a duplicate copy of large input files in Python memory.
    """
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise AudioConversionError(f"Audio file not found: {file_path}")
    if file_path.stat().st_size == 0:
        raise AudioConversionError(f"Empty audio file: {file_path}")

    native = _try_native_wav_file(file_path)
    if native is not None:
        if not native.pcm:
            raise AudioConversionError("WAV file contains no audio frames.")
        return native

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioConversionError(
            "Input is not 16kHz 16-bit mono WAV and 'ffmpeg' was not found in PATH. "
            "Install ffmpeg (e.g. 'brew install ffmpeg' or 'apt install ffmpeg') to decode "
            "mp3/m4a/ogg/webm/mp4/non-16kHz audio."
        )

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-vn",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioConversionError(
            f"ffmpeg transcoding timed out after {timeout_seconds:.0f}s."
        ) from exc
    except OSError as exc:
        raise AudioConversionError(f"Failed to launch ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise AudioConversionError(
            f"ffmpeg failed to decode audio ({file_path.name}): {err or proc.returncode}"
        )

    if not proc.stdout:
        raise AudioConversionError("Decoded audio contains no PCM samples.")

    return NormalizedAudio(pcm=proc.stdout)
