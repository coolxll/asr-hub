"""Modular Text-to-Speech (TTS) subsystem for asr-hub."""

from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice
from asr_hub.tts.registry import OPENAI_VOICE_ALIASES, TTSRegistry

__all__ = [
    "BaseTTSProvider",
    "MEDIA_TYPES",
    "OPENAI_VOICE_ALIASES",
    "TTSRegistry",
    "TTSResult",
    "TTSVoice",
]
