"""Unit tests for audio normalization."""

from __future__ import annotations

import io
import shutil
import wave

import pytest

from asr_hub.audio import AudioConversionError, normalize_audio


def _make_wav(sample_rate: int = 16000, channels: int = 1, duration_ms: int = 200) -> bytes:
    n_frames = int(sample_rate * duration_ms / 1000)
    pcm = b"\x00\x00" * n_frames * channels
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_native_16k_mono_wav_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # Even if ffmpeg is absent, native 16kHz 16-bit mono WAV succeeds
    monkeypatch.setattr(shutil, "which", lambda _: None)
    wav = _make_wav(16000, 1, 250)
    norm = normalize_audio(wav, filename="test.wav")
    assert norm.sample_rate == 16000
    assert norm.channels == 1
    assert norm.sample_width == 2
    assert len(norm.pcm) == 16000 * 2 // 4
    assert pytest.approx(norm.duration_seconds, rel=1e-3) == 0.25


def test_empty_audio_raises() -> None:
    with pytest.raises(AudioConversionError, match="Empty"):
        normalize_audio(b"")


def test_missing_ffmpeg_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    wav_44k = _make_wav(44100, 2, 100)
    with pytest.raises(AudioConversionError, match="ffmpeg"):
        normalize_audio(wav_44k, filename="stereo.wav")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_ffmpeg_resamples_44k_stereo_wav() -> None:
    wav_44k = _make_wav(44100, 2, 200)
    norm = normalize_audio(wav_44k, filename="stereo.wav")
    assert norm.sample_rate == 16000
    assert norm.channels == 1
    assert 0.15 <= norm.duration_seconds <= 0.25
