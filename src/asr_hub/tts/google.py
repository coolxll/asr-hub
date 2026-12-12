"""Google Translate free TTS provider (no API key, no login, pure HTTP)."""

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

GOOGLE_TTS_URL = "https://translate.google.com/translate_tts"
_DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

GOOGLE_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="google-zh-CN",
        name="Google 中文 (普通话)",
        provider="google_tts",
        language="zh-CN",
        gender="female",
        description="Google Translate free Mandarin voice",
    ),
    TTSVoice(
        id="google-zh-TW",
        name="Google 中文 (繁體)",
        provider="google_tts",
        language="zh-TW",
        gender="female",
        description="Google Translate free Traditional Chinese voice",
    ),
    TTSVoice(
        id="google-en",
        name="Google English",
        provider="google_tts",
        language="en-US",
        gender="female",
        description="Google Translate free English voice",
    ),
    TTSVoice(
        id="google-ja",
        name="Google 日本語",
        provider="google_tts",
        language="ja-JP",
        gender="female",
        description="Google Translate free Japanese voice",
    ),
    TTSVoice(
        id="google-ko",
        name="Google 한국어",
        provider="google_tts",
        language="ko-KR",
        gender="female",
        description="Google Translate free Korean voice",
    ),
]

_VOICE_TO_TL: dict[str, str] = {
    "google-zh-CN": "zh-CN",
    "google-zh-TW": "zh-TW",
    "google-en": "en",
    "google-ja": "ja",
    "google-ko": "ko",
}


class GoogleTranslateTTSProvider(BaseTTSProvider):
    name = "google_tts"
    label = "Google 翻译语音合成 (免费)"
    description = "Free no-key Google Translate TTS over HTTP (Mandarin, Traditional Chinese, English, Japanese, Korean)"
    kind = "cloud"

    def __init__(self, timeout_seconds: float = 30.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def list_voices(self) -> list[TTSVoice]:
        return list(GOOGLE_VOICES)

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

        chosen_voice = (voice or "google-zh-CN").strip()
        if chosen_voice not in _VOICE_TO_TL:
            chosen_voice = "google-zh-CN"
        tl = _VOICE_TO_TL[chosen_voice]
        tts_speed = "0.24" if float(speed) < 0.75 else "1"

        chunks = split_text_for_tts(text, max_chars=180)
        if not chunks:
            raise ValueError("Input text is empty.")

        t0 = time.monotonic()
        audio_parts: list[bytes] = []
        headers = {"User-Agent": _DEFAULT_UA}
        async with httpx.AsyncClient(timeout=self.timeout_seconds, follow_redirects=True) as client:
            for part in chunks:
                url = (
                    f"{GOOGLE_TTS_URL}?ie=UTF-8&client=tw-ob"
                    f"&tl={tl}&ttsspeed={tts_speed}&q={quote(part)}"
                )
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "").lower()
                if "audio" not in ctype and not resp.content.startswith((b"\xff\xf3", b"\xff\xfb", b"ID3")):
                    raise RuntimeError(
                        f"Google TTS returned non-audio response (content-type={ctype!r})."
                    )
                if not resp.content:
                    raise RuntimeError("Google TTS returned empty audio chunk.")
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
