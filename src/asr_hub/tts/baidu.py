"""Baidu Translate free TTS provider (no API key, no login, pure HTTP)."""

from __future__ import annotations

import time
from urllib.parse import quote

import httpx

from asr_hub.tts.base import (
    MEDIA_TYPES,
    BaseTTSProvider,
    TTSResult,
    TTSVoice,
    split_text_for_tts,
    transcode_audio,
)

BAIDU_TTS_URL = "https://fanyi.baidu.com/gettts"
_DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

BAIDU_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="baidu-zh",
        name="百度普通话 (女)",
        provider="baidu_tts",
        language="zh-CN",
        gender="female",
        description="百度翻译免费普通话语音（国内直连稳定）",
    ),
    TTSVoice(
        id="baidu-cte",
        name="百度粤语 (女)",
        provider="baidu_tts",
        language="zh-HK",
        gender="female",
        description="百度翻译免费粤语语音",
    ),
    TTSVoice(
        id="baidu-en",
        name="Baidu English",
        provider="baidu_tts",
        language="en-US",
        gender="female",
        description="Baidu Translate free English voice",
    ),
    TTSVoice(
        id="baidu-jp",
        name="百度日语 (日本語)",
        provider="baidu_tts",
        language="ja-JP",
        gender="female",
        description="Baidu Translate free Japanese voice",
    ),
]

_VOICE_TO_LAN: dict[str, str] = {
    "baidu-zh": "zh",
    "baidu-cte": "cte",
    "baidu-en": "en",
    "baidu-jp": "jp",
}


class BaiduTranslateTTSProvider(BaseTTSProvider):
    name = "baidu_tts"
    label = "百度翻译语音合成 (免费)"
    description = "Free no-key Baidu Translate TTS over HTTP (Mandarin, Cantonese, English, Japanese)"
    kind = "cloud"

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def list_voices(self) -> list[TTSVoice]:
        return list(BAIDU_VOICES)

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or "baidu-zh").strip()
        if chosen_voice not in _VOICE_TO_LAN:
            chosen_voice = "baidu-zh"
        lan = _VOICE_TO_LAN[chosen_voice]
        spd = max(1, min(9, round(float(speed) * 5)))

        chunks = split_text_for_tts(text, max_chars=180)
        if not chunks:
            raise ValueError("Input text is empty.")

        t0 = time.monotonic()
        audio_parts: list[bytes] = []
        headers = {"User-Agent": _DEFAULT_UA, "Referer": "https://fanyi.baidu.com/"}
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True) as client:
            for part in chunks:
                url = f"{BAIDU_TTS_URL}?lan={lan}&text={quote(part)}&spd={spd}&source=web"
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "").lower()
                if "audio" not in ctype and not resp.content.startswith((b"\xff\xf3", b"\xff\xfb", b"ID3")):
                    raise RuntimeError(
                        f"Baidu TTS returned non-audio response (content-type={ctype!r})."
                    )
                if not resp.content:
                    raise RuntimeError("Baidu TTS returned empty audio chunk.")
                audio_parts.append(resp.content)

        mp3_bytes = b"".join(audio_parts)
        final_bytes = await transcode_audio(mp3_bytes, "mp3", fmt)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return TTSResult(
            audio_bytes=final_bytes,
            media_type=MEDIA_TYPES[fmt],
            format=fmt,
            provider=self.name,
            voice=chosen_voice,
            latency_ms=latency_ms,
        )
