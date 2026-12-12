"""Volcengine Doubao TTS provider via v1 HTTP API."""

from __future__ import annotations

import base64
import binascii
import time
import uuid
from typing import Any

import httpx

from asr_hub.config import VolcengineTTSConfig
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, transcode_audio

VOLCENGINE_TTS_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="BV001_streaming",
        name="通用女声 (BV001_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="female",
        description="火山引擎豆包 通用中文女声",
    ),
    TTSVoice(
        id="BV002_streaming",
        name="通用男声 (BV002_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="male",
        description="火山引擎豆包 通用中文男声",
    ),
    TTSVoice(
        id="BV700_V2_streaming",
        name="灿灿 2.0 (BV700_V2_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="female",
        description="火山引擎豆包 灿灿 2.0 温柔女声",
    ),
    TTSVoice(
        id="BV701_V2_streaming",
        name="擎苍 2.0 (BV701_V2_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="male",
        description="火山引擎豆包 擎苍 2.0 磁性男声",
    ),
    TTSVoice(
        id="BV406_V2_streaming",
        name="梓梓 2.0 (BV406_V2_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="female",
        description="火山引擎豆包 梓梓 2.0 活泼女声",
    ),
    TTSVoice(
        id="BV102_streaming",
        name="儒雅青年 (BV102_streaming)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="male",
        description="火山引擎豆包 儒雅中文男声",
    ),
    TTSVoice(
        id="BV503_streaming",
        name="Arielle (BV503_streaming)",
        provider="volcengine_tts",
        language="en-US",
        gender="female",
        description="Volcengine Doubao English female voice",
    ),
    TTSVoice(
        id="BV504_streaming",
        name="Jackson (BV504_streaming)",
        provider="volcengine_tts",
        language="en-US",
        gender="male",
        description="Volcengine Doubao English male voice",
    ),
    TTSVoice(
        id="zh_female_cancan_mars_bigtts",
        name="灿灿 大模型 (zh_female_cancan_mars_bigtts)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="female",
        description="火山引擎豆包 大模型中文女声",
    ),
    TTSVoice(
        id="zh_male_M392_conversation_wvae_bigtts",
        name="自然男声 大模型 (zh_male_M392_conversation_wvae_bigtts)",
        provider="volcengine_tts",
        language="zh-CN",
        gender="male",
        description="火山引擎豆包 大模型对话中文男声",
    ),
]

_NATIVE_UPSTREAM_FORMATS: set[str] = {"mp3", "wav", "pcm"}


class VolcengineTTSProvider(BaseTTSProvider):
    name = "volcengine_tts"
    label = "火山引擎豆包 TTS"
    description = "Volcengine Doubao Speech TTS v1 HTTP API"
    kind = "remote"

    def __init__(self, config: VolcengineTTSConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return (
                False,
                "Set tts.volcengine.enabled=true, app_id, and access_token to enable Volcengine TTS",
            )
        if not (self.config.app_id or "").strip():
            return False, "Set tts.volcengine.app_id"
        if not (self.config.access_token or "").strip():
            return False, "Set tts.volcengine.access_token"
        if not (self.config.base_url or "").strip():
            return False, "Set tts.volcengine.base_url"
        return True, None

    async def list_voices(self) -> list[TTSVoice]:
        return list(VOLCENGINE_TTS_VOICES)

    @staticmethod
    def _extract_audio_bytes(payload: dict[str, Any]) -> bytes:
        code = payload.get("code")
        if code != 3000:
            message = payload.get("message") or "unknown error"
            raise RuntimeError(f"Volcengine TTS error {code}: {message}")

        raw_b64 = payload.get("data")
        if not raw_b64 or not isinstance(raw_b64, str):
            raise RuntimeError("Volcengine TTS response missing base64 'data'.")

        try:
            audio_bytes = base64.b64decode(raw_b64.strip())
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"Volcengine TTS returned invalid base64 audio: {exc}") from exc
        if not audio_bytes:
            raise RuntimeError("Volcengine TTS returned empty decoded audio.")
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
            raise RuntimeError(reason or "volcengine_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or self.config.default_voice or "BV001_streaming").strip()
        upstream_fmt = fmt if fmt in _NATIVE_UPSTREAM_FORMATS else "mp3"
        speed_ratio = max(0.2, min(3.0, float(speed)))

        url = (
            self.config.base_url or "https://openspeech.bytedance.com/api/v1/tts"
        ).strip()
        token = self.config.access_token.strip()
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer;{token}",
        }
        payload: dict[str, Any] = {
            "app": {
                "appid": self.config.app_id.strip(),
                "token": token,
                "cluster": (self.config.cluster or "volcano_tts").strip(),
            },
            "user": {
                "uid": "asr-hub",
            },
            "audio": {
                "voice_type": chosen_voice,
                "encoding": upstream_fmt,
                "speed_ratio": speed_ratio,
                "volume_ratio": 1.0,
                "pitch_ratio": 1.0,
            },
            "request": {
                "reqid": str(uuid.uuid4()),
                "text": text,
                "text_type": "plain",
                "operation": "query",
            },
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                snippet = resp.text[:300].strip()
                raise RuntimeError(
                    f"Volcengine TTS HTTP {resp.status_code}: {snippet or resp.reason_phrase}"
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
