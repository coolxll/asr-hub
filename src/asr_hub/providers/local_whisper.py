"""Optional local CPU-friendly faster-whisper ASR provider (lazy imported)."""

from __future__ import annotations

import importlib.util
import io
import threading
import time
import wave
from typing import Any

from asr_hub.config import LocalWhisperConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider


def _pcm_to_wav_buffer(pcm_bytes: bytes, sample_rate: int = 16000) -> io.BytesIO:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    buf.seek(0)
    return buf


class LocalWhisperProvider(BaseASRProvider):
    name = "local_whisper"
    label = "本地 Whisper (faster-whisper)"
    description = "Local CPU/GPU Whisper via faster-whisper (optional extra: local-whisper)"
    kind = "local"
    install_hint = "uv sync --extra local-whisper"

    def __init__(self, config: LocalWhisperConfig, glossary_prompt: str | None = None) -> None:
        self.config = config
        self.glossary_prompt = glossary_prompt
        self._model: Any = None
        self._model_key: tuple[str, str, str, int] | None = None
        self._lock = threading.Lock()

    def is_available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("faster_whisper") is None:
            return False, f"faster-whisper not installed. Install with: {self.install_hint}"
        return True, None

    def _get_model(self) -> Any:
        key = (
            self.config.model,
            self.config.device,
            self.config.compute_type,
            self.config.cpu_threads,
        )
        with self._lock:
            if self._model is not None and self._model_key == key:
                return self._model
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            device = "cpu" if self.config.device == "auto" else self.config.device
            kwargs: dict[str, Any] = {
                "device": device,
                "compute_type": self.config.compute_type,
            }
            if self.config.cpu_threads > 0:
                kwargs["cpu_threads"] = self.config.cpu_threads
            self._model = WhisperModel(self.config.model, **kwargs)
            self._model_key = key
            return self._model

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
        initial_prompt: str | None = None,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_whisper is unavailable")

        t0 = time.monotonic()
        model = self._get_model()
        import numpy as np  # type: ignore[import-not-found]

        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        kwargs: dict[str, Any] = {
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
        }
        if self.config.language:
            kwargs["language"] = self.config.language
        prompt = (initial_prompt or self.config.initial_prompt or self.glossary_prompt or "").strip()
        if prompt:
            kwargs["initial_prompt"] = prompt
        segments, info = model.transcribe(audio_np, **kwargs)
        text = "".join(seg.text for seg in segments).strip()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(
            text=text,
            provider=self.name,
            latency_ms=latency_ms,
            extra={
                "model": self.config.model,
                "language": getattr(info, "language", None),
            },
        )
