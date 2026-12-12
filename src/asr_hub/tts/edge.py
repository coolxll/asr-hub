"""Microsoft Edge Neural TTS provider (free, no API key, via edge-tts)."""

from __future__ import annotations

import importlib.util
import time
from typing import Any

from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, transcode_audio

CURATED_EDGE_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="zh-CN-XiaoxiaoNeural",
        name="晓晓 (普通话·女)",
        provider="edge",
        language="zh-CN",
        gender="female",
        description="温暖自然，通用新闻/对话首选",
    ),
    TTSVoice(
        id="zh-CN-YunxiNeural",
        name="云希 (普通话·男)",
        provider="edge",
        language="zh-CN",
        gender="male",
        description="阳光自然，适合旁白与有声书",
    ),
    TTSVoice(
        id="zh-CN-YunjianNeural",
        name="云健 (普通话·男)",
        provider="edge",
        language="zh-CN",
        gender="male",
        description="沉稳有力，适合解说与体育播报",
    ),
    TTSVoice(
        id="zh-CN-XiaoyiNeural",
        name="晓伊 (普通话·女)",
        provider="edge",
        language="zh-CN",
        gender="female",
        description="活泼亲切，适合动漫与轻松场景",
    ),
    TTSVoice(
        id="zh-CN-YunxiaNeural",
        name="云夏 (普通话·男童)",
        provider="edge",
        language="zh-CN",
        gender="male",
        description="可爱童声",
    ),
    TTSVoice(
        id="zh-CN-YunyangNeural",
        name="云扬 (普通话·男)",
        provider="edge",
        language="zh-CN",
        gender="male",
        description="专业新闻播音腔",
    ),
    TTSVoice(
        id="zh-CN-liaoning-XiaobeiNeural",
        name="晓北 (东北话·女)",
        provider="edge",
        language="zh-CN",
        gender="female",
        description="幽默东北方言",
    ),
    TTSVoice(
        id="zh-CN-shaanxi-XiaoniNeural",
        name="晓妮 (陕西话·女)",
        provider="edge",
        language="zh-CN",
        gender="female",
        description="地道陕西方言",
    ),
    TTSVoice(
        id="zh-HK-HiuMaanNeural",
        name="曉曼 (粤语·女)",
        provider="edge",
        language="zh-HK",
        gender="female",
        description="香港粤语女声",
    ),
    TTSVoice(
        id="zh-HK-WanLungNeural",
        name="雲龍 (粤语·男)",
        provider="edge",
        language="zh-HK",
        gender="male",
        description="香港粤语男声",
    ),
    TTSVoice(
        id="zh-TW-HsiaoChenNeural",
        name="曉臻 (台湾国语·女)",
        provider="edge",
        language="zh-TW",
        gender="female",
        description="温柔台湾国语女声",
    ),
    TTSVoice(
        id="zh-TW-YunJheNeural",
        name="雲哲 (台湾国语·男)",
        provider="edge",
        language="zh-TW",
        gender="male",
        description="自然台湾国语男声",
    ),
    TTSVoice(
        id="en-US-AriaNeural",
        name="Aria (English US · Female)",
        provider="edge",
        language="en-US",
        gender="female",
        description="Natural American English female",
    ),
    TTSVoice(
        id="en-US-GuyNeural",
        name="Guy (English US · Male)",
        provider="edge",
        language="en-US",
        gender="male",
        description="Natural American English male",
    ),
    TTSVoice(
        id="ja-JP-NanamiNeural",
        name="Nanami (日本語 · 女)",
        provider="edge",
        language="ja-JP",
        gender="female",
        description="Natural Japanese female",
    ),
]


def _speed_to_edge_rate(speed: float) -> str:
    clamped = max(0.5, min(2.0, float(speed)))
    pct = round((clamped - 1.0) * 100)
    return f"{pct:+d}%"


class EdgeTTSProvider(BaseTTSProvider):
    name = "edge"
    label = "Microsoft Edge Neural TTS"
    description = "Free Microsoft Edge online neural voices (Chinese, Cantonese, Taiwan, English, Japanese)"
    kind = "cloud"
    install_hint = "uv add edge-tts"

    def __init__(self, default_voice: str = "zh-CN-XiaoxiaoNeural") -> None:
        self.default_voice = default_voice
        self._all_voices_cache: list[TTSVoice] | None = None

    def is_available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("edge_tts") is None:
            return False, f"edge-tts not installed. Install with: {self.install_hint}"
        return True, None

    async def list_voices(self, include_all: bool = False) -> list[TTSVoice]:
        if not include_all:
            return list(CURATED_EDGE_VOICES)
        if self._all_voices_cache is not None:
            return list(self._all_voices_cache)
        ok, _ = self.is_available()
        if not ok:
            return list(CURATED_EDGE_VOICES)

        import edge_tts

        raw_voices: list[dict[str, Any]] = await edge_tts.list_voices()
        curated_by_id = {v.id: v for v in CURATED_EDGE_VOICES}
        out: list[TTSVoice] = []
        seen: set[str] = set()
        # Keep curated voices first
        for cv in CURATED_EDGE_VOICES:
            out.append(cv)
            seen.add(cv.id)
        for item in raw_voices:
            short_name = str(item.get("ShortName") or "").strip()
            if not short_name or short_name in seen:
                continue
            seen.add(short_name)
            locale = str(item.get("Locale") or "")
            gender = str(item.get("Gender") or "neutral").lower()
            friendly = str(item.get("FriendlyName") or short_name)
            out.append(
                curated_by_id.get(short_name)
                or TTSVoice(
                    id=short_name,
                    name=friendly,
                    provider=self.name,
                    language=locale,
                    gender=gender,
                    description=f"Edge Neural ({locale})",
                )
            )
        self._all_voices_cache = out
        return list(out)

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "edge-tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        chosen_voice = (voice or self.default_voice or "zh-CN-XiaoxiaoNeural").strip()
        rate = _speed_to_edge_rate(speed)

        import edge_tts

        t0 = time.monotonic()
        communicate = edge_tts.Communicate(text=text, voice=chosen_voice, rate=rate)
        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                data = chunk.get("data")
                if isinstance(data, (bytes, bytearray)):
                    chunks.append(bytes(data))
        mp3_bytes = b"".join(chunks)
        if not mp3_bytes:
            raise RuntimeError(f"Edge TTS returned empty audio for voice '{chosen_voice}'.")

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
