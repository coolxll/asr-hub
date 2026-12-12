"""Xiaomi MiMo TTS provider via OpenAI-compatible Chat Completions (/v1/chat/completions).

Supports both MiMo Token Plan subscriptions (``tp-...`` keys against regional
``https://token-plan-*.xiaomimimo.com/v1`` endpoints) and pay-as-you-go API keys
(``https://api.xiaomimimo.com/v1``).
"""

from __future__ import annotations

import base64
import binascii
import time
from pathlib import Path
from typing import Any

import httpx

from asr_hub.config import MiMoTTSConfig
from asr_hub.tts.base import (
    MEDIA_TYPES,
    BaseTTSProvider,
    TTSResult,
    TTSVoice,
    transcode_audio,
)

MIMO_TTS_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="mimo_default",
        name="MiMo 默认",
        provider="mimo_tts",
        language="zh-CN",
        gender="neutral",
        description="MiMo-V2.5-TTS universal default voice",
    ),
    TTSVoice(
        id="茉莉",
        name="茉莉 (Moli)",
        provider="mimo_tts",
        language="zh-CN",
        gender="female",
        description="MiMo-V2.5-TTS 温柔中文女声",
    ),
    TTSVoice(
        id="冰糖",
        name="冰糖 (Bingtang)",
        provider="mimo_tts",
        language="zh-CN",
        gender="female",
        description="MiMo-V2.5-TTS 清甜中文女声",
    ),
    TTSVoice(
        id="苏打",
        name="苏打 (Soda)",
        provider="mimo_tts",
        language="zh-CN",
        gender="male",
        description="MiMo-V2.5-TTS 清爽中文男声",
    ),
    TTSVoice(
        id="白桦",
        name="白桦 (Baihua)",
        provider="mimo_tts",
        language="zh-CN",
        gender="male",
        description="MiMo-V2.5-TTS 沉稳中文男声",
    ),
    TTSVoice(
        id="Mia",
        name="Mia",
        provider="mimo_tts",
        language="en-US",
        gender="female",
        description="MiMo-V2.5-TTS English female voice",
    ),
    TTSVoice(
        id="Chloe",
        name="Chloe",
        provider="mimo_tts",
        language="en-US",
        gender="female",
        description="MiMo-V2.5-TTS English female voice",
    ),
    TTSVoice(
        id="Milo",
        name="Milo",
        provider="mimo_tts",
        language="en-US",
        gender="male",
        description="MiMo-V2.5-TTS English male voice",
    ),
    TTSVoice(
        id="Dean",
        name="Dean",
        provider="mimo_tts",
        language="en-US",
        gender="male",
        description="MiMo-V2.5-TTS English male voice",
    ),
    TTSVoice(
        id="default_zh",
        name="默认中文女声 (default_zh)",
        provider="mimo_tts",
        language="zh-CN",
        gender="female",
        description="MiMo legacy default Chinese female voice",
    ),
    TTSVoice(
        id="default_en",
        name="默认英文女声 (default_en)",
        provider="mimo_tts",
        language="en-US",
        gender="female",
        description="MiMo legacy default English female voice",
    ),
]

MIMO_OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "mimo_default",
    "echo": "苏打",
    "onyx": "白桦",
    "nova": "茉莉",
    "shimmer": "冰糖",
    "fable": "Mia",
}

_NATIVE_UPSTREAM_FORMATS: set[str] = {"mp3", "wav"}


class MiMoTTSProvider(BaseTTSProvider):
    name = "mimo_tts"
    label = "小米 MiMo TTS"
    description = (
        "Xiaomi MiMo-V2.5-TTS via /v1/chat/completions "
        "(supports Token Plan tp-* & pay-as-you-go API keys)"
    )
    kind = "cloud"

    def __init__(self, config: MiMoTTSConfig) -> None:
        self.config = config

    def _resolve_api_key(self) -> str:
        direct = (self.config.api_key or "").strip()
        if direct:
            return direct
        key_file = (self.config.api_key_file or "").strip()
        if key_file:
            path = Path(key_file).expanduser()
            if path.is_file():
                try:
                    for line in path.read_text(encoding="utf-8").splitlines():
                        cleaned = line.strip()
                        if cleaned and not cleaned.startswith("#"):
                            return cleaned
                except OSError:
                    return ""
        return ""

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Set tts.mimo.enabled=true and api_key to enable MiMo TTS"
        if not self.config.base_url.strip():
            return (
                False,
                "Set tts.mimo.base_url (e.g. https://token-plan-cn.xiaomimimo.com/v1)",
            )
        if not self._resolve_api_key():
            return False, "Set tts.mimo.api_key or tts.mimo.api_key_file"
        return True, None

    async def list_voices(self) -> list[TTSVoice]:
        return list(MIMO_TTS_VOICES)

    def _build_style_instruction(self, speed: float) -> str:
        parts: list[str] = []
        base_style = (self.config.style_prompt or "").strip()
        if base_style:
            parts.append(base_style)
        if abs(speed - 1.0) >= 0.05:
            parts.append(f"语速约 {speed:.2f}x")
        return "；".join(parts)

    @staticmethod
    def _extract_audio_bytes(data: dict[str, Any]) -> bytes:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("MiMo TTS response missing 'choices'.")
        first = choices[0]
        if not isinstance(first, dict):
            raise RuntimeError("MiMo TTS response has invalid choice entry.")
        message = first.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("MiMo TTS response missing 'message'.")
        audio_obj = message.get("audio")
        if not isinstance(audio_obj, dict) or not audio_obj.get("data"):
            raise RuntimeError(
                "MiMo TTS response missing 'choices[0].message.audio.data'. "
                "Verify the configured model supports TTS output (e.g. mimo-v2.5-tts)."
            )
        raw_b64 = str(audio_obj["data"]).strip()
        try:
            audio_bytes = base64.b64decode(raw_b64)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"MiMo TTS returned invalid base64 audio: {exc}") from exc
        if not audio_bytes:
            raise RuntimeError("MiMo TTS returned empty decoded audio.")
        return audio_bytes

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "mimo_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or self.config.default_voice or "mimo_default").strip()
        upstream_fmt = fmt if fmt in _NATIVE_UPSTREAM_FORMATS else "wav"

        base = self.config.base_url.strip().rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        api_key = self._resolve_api_key()
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        messages: list[dict[str, str]] = []
        style_instruction = self._build_style_instruction(float(speed))
        if style_instruction:
            messages.append({"role": "user", "content": style_instruction})
        messages.append({"role": "assistant", "content": text})

        payload: dict[str, Any] = {
            "model": (self.config.model or "mimo-v2.5-tts").strip(),
            "messages": messages,
            "audio": {
                "format": upstream_fmt,
                "voice": chosen_voice,
            },
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                snippet = resp.text[:300].strip()
                raise RuntimeError(
                    f"MiMo TTS HTTP {resp.status_code}: {snippet or resp.reason_phrase}"
                )
            data = resp.json()

        raw_audio = self._extract_audio_bytes(data)
        final_bytes = await transcode_audio(raw_audio, upstream_fmt, fmt)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return TTSResult(
            audio_bytes=final_bytes,
            media_type=MEDIA_TYPES[fmt],
            format=fmt,
            provider=self.name,
            voice=chosen_voice,
            latency_ms=latency_ms,
        )
