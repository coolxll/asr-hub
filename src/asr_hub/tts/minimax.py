"""MiniMax Speech TTS provider via /v1/t2a_v2 HTTP API."""

from __future__ import annotations

import time
from typing import Any
from urllib.parse import quote

import httpx

from asr_hub.config import MiniMaxTTSConfig
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, transcode_audio

MINIMAX_TTS_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="male-qn-qingse",
        name="青涩青年 (male-qn-qingse)",
        provider="minimax_tts",
        language="zh-CN",
        gender="male",
        description="MiniMax 清爽青年中文男声",
    ),
    TTSVoice(
        id="male-qn-jingying",
        name="精英青年 (male-qn-jingying)",
        provider="minimax_tts",
        language="zh-CN",
        gender="male",
        description="MiniMax 精英商务中文男声",
    ),
    TTSVoice(
        id="male-qn-badao",
        name="霸道青年 (male-qn-badao)",
        provider="minimax_tts",
        language="zh-CN",
        gender="male",
        description="MiniMax 沉稳磁性中文男声",
    ),
    TTSVoice(
        id="female-shaonv",
        name="少女 (female-shaonv)",
        provider="minimax_tts",
        language="zh-CN",
        gender="female",
        description="MiniMax 活泼中文少女声",
    ),
    TTSVoice(
        id="female-yujie",
        name="御姐 (female-yujie)",
        provider="minimax_tts",
        language="zh-CN",
        gender="female",
        description="MiniMax 优雅大气中文女声",
    ),
    TTSVoice(
        id="female-chengshu",
        name="成熟女性 (female-chengshu)",
        provider="minimax_tts",
        language="zh-CN",
        gender="female",
        description="MiniMax 知性成熟中文女声",
    ),
    TTSVoice(
        id="female-tianmei",
        name="甜美女性 (female-tianmei)",
        provider="minimax_tts",
        language="zh-CN",
        gender="female",
        description="MiniMax 温柔甜美中文女声",
    ),
    TTSVoice(
        id="presenter_male",
        name="男性主持人 (presenter_male)",
        provider="minimax_tts",
        language="zh-CN",
        gender="male",
        description="MiniMax 专业播报中文男声",
    ),
    TTSVoice(
        id="presenter_female",
        name="女性主持人 (presenter_female)",
        provider="minimax_tts",
        language="zh-CN",
        gender="female",
        description="MiniMax 专业播报中文女声",
    ),
    TTSVoice(
        id="English_Graceful_Lady",
        name="Graceful Lady",
        provider="minimax_tts",
        language="en-US",
        gender="female",
        description="MiniMax English female voice",
    ),
    TTSVoice(
        id="English_Trustworthy_Man",
        name="Trustworthy Man",
        provider="minimax_tts",
        language="en-US",
        gender="male",
        description="MiniMax English male voice",
    ),
]

_NATIVE_UPSTREAM_FORMATS: set[str] = {"mp3", "wav", "flac", "pcm"}


class MiniMaxTTSProvider(BaseTTSProvider):
    name = "minimax_tts"
    label = "MiniMax Speech TTS"
    description = "MiniMax Speech-02 / T2A v2 remote TTS (/v1/t2a_v2)"
    kind = "remote"

    def __init__(self, config: MiniMaxTTSConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Set tts.minimax.enabled=true and api_key to enable MiniMax TTS"
        if not (self.config.api_key or "").strip():
            return False, "Set tts.minimax.api_key"
        if not (self.config.base_url or "").strip():
            return False, "Set tts.minimax.base_url (e.g. https://api.minimax.chat)"
        return True, None

    async def list_voices(self) -> list[TTSVoice]:
        return list(MINIMAX_TTS_VOICES)

    def _build_url(self) -> str:
        base = (self.config.base_url or "https://api.minimax.chat").strip().rstrip("/")
        if base.endswith("/v1/t2a_v2"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/t2a_v2"
        else:
            url = f"{base}/v1/t2a_v2"
        group_id = (self.config.group_id or "").strip()
        if group_id:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}GroupId={quote(group_id, safe='')}"
        return url

    @staticmethod
    def _extract_audio_bytes(payload: dict[str, Any]) -> bytes:
        base_resp = payload.get("base_resp")
        if isinstance(base_resp, dict):
            status_code = base_resp.get("status_code", 0)
            if status_code not in (0, None):
                status_msg = base_resp.get("status_msg") or "unknown error"
                raise RuntimeError(f"MiniMax TTS error {status_code}: {status_msg}")

        data_obj = payload.get("data")
        if not isinstance(data_obj, dict) or not data_obj.get("audio"):
            raise RuntimeError("MiniMax TTS response missing 'data.audio'.")

        hex_audio = str(data_obj["audio"]).strip()
        try:
            audio_bytes = bytes.fromhex(hex_audio)
        except ValueError as exc:
            raise RuntimeError(f"MiniMax TTS returned invalid hex audio: {exc}") from exc
        if not audio_bytes:
            raise RuntimeError("MiniMax TTS returned empty decoded audio.")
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
            raise RuntimeError(reason or "minimax_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or self.config.default_voice or "male-qn-qingse").strip()
        upstream_fmt = fmt if fmt in _NATIVE_UPSTREAM_FORMATS else "mp3"
        clamped_speed = max(0.5, min(2.0, float(speed)))

        url = self._build_url()
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.config.api_key.strip()}",
        }
        payload: dict[str, Any] = {
            "model": (self.config.model or "speech-02-hd").strip(),
            "text": text,
            "stream": False,
            "voice_setting": {
                "voice_id": chosen_voice,
                "speed": clamped_speed,
                "vol": 1.0,
                "pitch": 0,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": upstream_fmt,
                "channel": 1,
            },
        }

        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                snippet = resp.text[:300].strip()
                raise RuntimeError(
                    f"MiniMax TTS HTTP {resp.status_code}: {snippet or resp.reason_phrase}"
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
