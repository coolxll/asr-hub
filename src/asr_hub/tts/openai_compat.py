"""Optional OpenAI-compatible remote TTS provider (/v1/audio/speech)."""

from __future__ import annotations

import time

import httpx

from asr_hub.config import OpenAITTSConfig
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice

OPENAI_TTS_VOICES: list[TTSVoice] = [
    TTSVoice(id="alloy", name="Alloy", provider="openai_compat_tts", language="multilingual", gender="neutral", description="OpenAI Alloy"),
    TTSVoice(id="echo", name="Echo", provider="openai_compat_tts", language="multilingual", gender="male", description="OpenAI Echo"),
    TTSVoice(id="fable", name="Fable", provider="openai_compat_tts", language="multilingual", gender="neutral", description="OpenAI Fable"),
    TTSVoice(id="onyx", name="Onyx", provider="openai_compat_tts", language="multilingual", gender="male", description="OpenAI Onyx"),
    TTSVoice(id="nova", name="Nova", provider="openai_compat_tts", language="multilingual", gender="female", description="OpenAI Nova"),
    TTSVoice(id="shimmer", name="Shimmer", provider="openai_compat_tts", language="multilingual", gender="female", description="OpenAI Shimmer"),
]


class OpenAICompatTTSProvider(BaseTTSProvider):
    name = "openai_compat_tts"
    label = "OpenAI 兼容 TTS"
    description = "Proxy any remote OpenAI-compatible /v1/audio/speech endpoint"
    kind = "cloud"

    def __init__(self, config: OpenAITTSConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Set tts.openai_compat.enabled=true and base_url to enable"
        if not self.config.base_url.strip():
            return False, "Set tts.openai_compat.base_url (e.g. https://api.openai.com/v1)"
        return True, None

    async def list_voices(self) -> list[TTSVoice]:
        return list(OPENAI_TTS_VOICES)

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "openai_compat_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or "alloy").strip()
        base = self.config.base_url.rstrip("/")
        url = base if base.endswith("/audio/speech") else f"{base}/audio/speech"

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        payload = {
            "model": self.config.model or "tts-1",
            "input": text,
            "voice": chosen_voice,
            "response_format": fmt,
            "speed": max(0.25, min(4.0, float(speed))),
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            audio_bytes = resp.content
        if not audio_bytes:
            raise RuntimeError("OpenAI-compatible TTS endpoint returned empty audio.")

        latency_ms = int((time.monotonic() - t0) * 1000)
        return TTSResult(
            audio_bytes=audio_bytes,
            media_type=MEDIA_TYPES[fmt],
            format=fmt,
            provider=self.name,
            voice=chosen_voice,
            latency_ms=latency_ms,
        )
