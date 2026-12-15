"""TTS provider registry, OpenAI voice alias mapping, and auto fallback."""

from __future__ import annotations

from typing import Any

from asr_hub.config import AppConfig
from asr_hub.tts.baidu import BaiduTranslateTTSProvider
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice
from asr_hub.tts.edge import EdgeTTSProvider
from asr_hub.tts.google import GoogleTranslateTTSProvider
from asr_hub.tts.kokoro import LocalKokoroTTSProvider
from asr_hub.tts.local_sherpa import LocalSherpaTTSProvider
from asr_hub.tts.mimo import MIMO_OPENAI_VOICE_ALIASES, MiMoTTSProvider
from asr_hub.tts.minimax import MiniMaxTTSProvider
from asr_hub.tts.openai_compat import OpenAICompatTTSProvider
from asr_hub.tts.volcengine import VolcengineTTSProvider

OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "zh-CN-XiaoxiaoNeural",
    "echo": "zh-CN-YunxiNeural",
    "onyx": "zh-CN-YunjianNeural",
    "nova": "zh-CN-XiaoyiNeural",
    "shimmer": "zh-CN-YunxiaNeural",
    "fable": "zh-CN-YunyangNeural",
}

OPENAI_TTS_MODEL_ALIASES: set[str] = {
    "tts-1",
    "tts-1-hd",
    "gpt-4o-mini-tts",
    "auto",
    "",
}


class TTSRegistry:
    """Manages enabled TTS providers, voice catalog, OpenAI voice aliases, and auto fallback."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._providers: dict[str, BaseTTSProvider] = {}
        self._build_default_providers()

    def _build_default_providers(self) -> None:
        defaults: list[BaseTTSProvider] = [
            EdgeTTSProvider(default_voice=self.config.tts.default_voice),
            BaiduTranslateTTSProvider(),
            GoogleTranslateTTSProvider(),
            LocalSherpaTTSProvider(self.config.tts),
            LocalKokoroTTSProvider(self.config.tts.kokoro),
            OpenAICompatTTSProvider(self.config.tts.openai_compat),
            MiMoTTSProvider(self.config.tts.mimo),
            MiniMaxTTSProvider(self.config.tts.minimax),
            VolcengineTTSProvider(self.config.tts.volcengine),
        ]
        for prov in defaults:
            self._providers[prov.name] = prov

    def sync_config(self, config: AppConfig) -> None:
        self.config = config
        edge = self._providers.get("edge")
        if isinstance(edge, EdgeTTSProvider):
            edge.default_voice = config.tts.default_voice
        sherpa = self._providers.get("local_sherpa_tts")
        if isinstance(sherpa, LocalSherpaTTSProvider):
            sherpa.config = config.tts
        kokoro = self._providers.get("local_kokoro_tts")
        if isinstance(kokoro, LocalKokoroTTSProvider):
            kokoro.config = config.tts.kokoro
        oai = self._providers.get("openai_compat_tts")
        if isinstance(oai, OpenAICompatTTSProvider):
            oai.config = config.tts.openai_compat
        mimo = self._providers.get("mimo_tts")
        if isinstance(mimo, MiMoTTSProvider):
            mimo.config = config.tts.mimo
        minimax = self._providers.get("minimax_tts")
        if isinstance(minimax, MiniMaxTTSProvider):
            minimax.config = config.tts.minimax
        volc = self._providers.get("volcengine_tts")
        if isinstance(volc, VolcengineTTSProvider):
            volc.config = config.tts.volcengine

    def register(self, provider: BaseTTSProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> BaseTTSProvider:
        if name not in self._providers:
            raise KeyError(f"Unknown TTS provider: {name}")
        return self._providers[name]

    def list_info(self) -> list[dict[str, Any]]:
        enabled_set = set(self.config.tts.enabled_providers)
        items: list[dict[str, Any]] = []
        for name, prov in self._providers.items():
            ok, reason = prov.is_available()
            items.append(
                {
                    "name": prov.name,
                    "label": prov.label,
                    "description": prov.description,
                    "kind": prov.kind,
                    "available": ok,
                    "unavailable_reason": reason,
                    "install_hint": prov.install_hint,
                    "enabled": name in enabled_set,
                }
            )
        return items

    def enabled_chain(self) -> list[BaseTTSProvider]:
        chain: list[BaseTTSProvider] = []
        for name in self.config.tts.enabled_providers:
            prov = self._providers.get(name)
            if prov is None:
                continue
            ok, _ = prov.is_available()
            if ok:
                chain.append(prov)
        return chain

    def resolve_voice(self, voice: str | None, provider_name: str) -> str | None:
        """Map OpenAI voice aliases and apply provider-appropriate defaults."""
        raw = (voice or "").strip()
        if provider_name == "openai_compat_tts":
            return raw or "alloy"

        if provider_name == "mimo_tts":
            if raw.lower() in MIMO_OPENAI_VOICE_ALIASES:
                return MIMO_OPENAI_VOICE_ALIASES[raw.lower()]
            return raw or self.config.tts.mimo.default_voice or "mimo_default"

        if raw.lower() in OPENAI_VOICE_ALIASES:
            if provider_name == "edge":
                return OPENAI_VOICE_ALIASES[raw.lower()]
            # Non-edge provider: let provider pick its own default voice
            return None

        if not raw:
            if provider_name == "edge":
                return self.config.tts.default_voice or "zh-CN-XiaoxiaoNeural"
            return None

        return raw

    def resolve_provider_from_model(self, model: str | None) -> str:
        """Map OpenAI `model` field ('tts-1', 'tts-1-hd', or explicit provider name) to provider."""
        raw = (model or "").strip()
        if raw.lower() in OPENAI_TTS_MODEL_ALIASES:
            return self.config.tts.default_provider or "auto"
        if raw in self._providers:
            return raw
        if raw.lower().startswith("mimo-"):
            return "mimo_tts"
        return self.config.tts.default_provider or "auto"

    async def list_voices(
        self,
        provider: str | None = None,
        lang: str | None = None,
        include_all: bool = False,
    ) -> list[TTSVoice]:
        if provider and provider != "auto":
            provs = [self.get(provider)]
        else:
            provs = self.enabled_chain()
            if not provs:
                provs = list(self._providers.values())

        voices: list[TTSVoice] = []
        for prov in provs:
            if isinstance(prov, EdgeTTSProvider):
                p_voices = await prov.list_voices(include_all=include_all)
            else:
                p_voices = await prov.list_voices()
            voices.extend(p_voices)

        if lang:
            lang_q = lang.strip().lower()
            voices = [v for v in voices if lang_q in v.language.lower()]
        return voices

    async def synthesize(
        self,
        text: str,
        provider: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> tuple[TTSResult, list[dict[str, str]]]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input text is empty.")
        max_chars = self.config.tts.max_text_chars
        if len(cleaned) > max_chars:
            raise ValueError(
                f"Input text length ({len(cleaned)}) exceeds max_text_chars ({max_chars})."
            )
        fmt = (response_format or "mp3").lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(
                f"Unsupported response_format '{response_format}'. "
                f"Supported: {', '.join(MEDIA_TYPES)}"
            )
        spd = float(speed)
        if not (0.25 <= spd <= 4.0):
            raise ValueError("speed must be between 0.25 and 4.0.")

        target = (provider or self.config.tts.default_provider or "auto").strip()
        if target != "auto":
            prov = self.get(target)
            ok, reason = prov.is_available()
            if not ok:
                detail = f": {reason}" if reason else "."
                raise RuntimeError(f"TTS provider '{target}' is unavailable{detail}")
            resolved_voice = self.resolve_voice(voice, prov.name)
            res = await prov.synthesize(
                cleaned,
                voice=resolved_voice,
                speed=spd,
                response_format=fmt,
            )
            return res, []

        chain = self.enabled_chain()
        if not chain:
            raise RuntimeError("No available TTS providers in enabled_providers.")

        attempts: list[dict[str, str]] = []
        for prov in chain:
            resolved_voice = self.resolve_voice(voice, prov.name)
            try:
                res = await prov.synthesize(
                    cleaned,
                    voice=resolved_voice,
                    speed=spd,
                    response_format=fmt,
                )
                return res, attempts
            except Exception as exc:
                attempts.append({"provider": prov.name, "error": str(exc)})

        summary = "; ".join(f"{a['provider']}: {a['error']}" for a in attempts)
        raise RuntimeError(f"All TTS providers failed: {summary}")
