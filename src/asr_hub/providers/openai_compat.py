"""Optional OpenAI-compatible remote ASR provider."""

from __future__ import annotations

import io
import time
import wave

import httpx

from asr_hub.config import OpenAIASRConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class OpenAICompatASRProvider(BaseASRProvider):
    name = "openai_compat"
    label = "OpenAI-Compatible ASR"
    description = "Remote OpenAI-compatible /audio/transcriptions endpoint (optional)"
    kind = "remote"
    install_hint: str | None = None

    def __init__(self, config: OpenAIASRConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Disabled in config (enable openai_asr and set base_url)"
        if not self.config.base_url:
            return False, "Missing openai_asr.base_url"
        return True, None

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "OpenAI-compatible ASR provider is not configured")

        t0 = time.monotonic()
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/audio/transcriptions") else f"{base}/audio/transcriptions"
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        wav_bytes = _pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
        req_timeout = min(timeout, self.config.timeout_seconds)

        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                url,
                headers=headers,
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data={"model": self.config.model, "response_format": "json"},
            )
            resp.raise_for_status()
            payload = resp.json()

        text = str(payload.get("text", "")).strip()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(text=text, provider=self.name, latency_ms=latency_ms)
