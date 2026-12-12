"""Optional local offline Kokoro ONNX TTS provider (lazy imported)."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import io
import re
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any

from asr_hub.config import LocalKokoroTTSConfig
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, transcode_audio

KOKORO_PRESET_VOICES: list[TTSVoice] = [
    TTSVoice(
        id="zf_xiaobei",
        name="小贝 (zf_xiaobei)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="female",
        description="Kokoro ONNX 中文女声 小贝",
    ),
    TTSVoice(
        id="zf_xiaoni",
        name="小妮 (zf_xiaoni)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="female",
        description="Kokoro ONNX 中文女声 小妮",
    ),
    TTSVoice(
        id="zf_xiaoxiao",
        name="晓晓 (zf_xiaoxiao)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="female",
        description="Kokoro ONNX 中文女声 晓晓",
    ),
    TTSVoice(
        id="zf_xiaoyi",
        name="小艺 (zf_xiaoyi)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="female",
        description="Kokoro ONNX 中文女声 小艺",
    ),
    TTSVoice(
        id="zm_yunjian",
        name="云健 (zm_yunjian)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="male",
        description="Kokoro ONNX 中文男声 云健",
    ),
    TTSVoice(
        id="zm_yunxi",
        name="云希 (zm_yunxi)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="male",
        description="Kokoro ONNX 中文男声 云希",
    ),
    TTSVoice(
        id="zm_yunxia",
        name="云夏 (zm_yunxia)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="male",
        description="Kokoro ONNX 中文男声 云夏",
    ),
    TTSVoice(
        id="zm_yunyang",
        name="云扬 (zm_yunyang)",
        provider="local_kokoro_tts",
        language="zh-CN",
        gender="male",
        description="Kokoro ONNX 中文男声 云扬",
    ),
    TTSVoice(
        id="af_heart",
        name="Heart (af_heart)",
        provider="local_kokoro_tts",
        language="en-US",
        gender="female",
        description="Kokoro ONNX American English female voice",
    ),
    TTSVoice(
        id="af_bella",
        name="Bella (af_bella)",
        provider="local_kokoro_tts",
        language="en-US",
        gender="female",
        description="Kokoro ONNX American English female voice",
    ),
    TTSVoice(
        id="am_adam",
        name="Adam (am_adam)",
        provider="local_kokoro_tts",
        language="en-US",
        gender="male",
        description="Kokoro ONNX American English male voice",
    ),
    TTSVoice(
        id="bf_emma",
        name="Emma (bf_emma)",
        provider="local_kokoro_tts",
        language="en-GB",
        gender="female",
        description="Kokoro ONNX British English female voice",
    ),
]

_PRESET_BY_ID: dict[str, TTSVoice] = {v.id: v for v in KOKORO_PRESET_VOICES}

_VOICE_PREFIX_META: dict[str, tuple[str, str]] = {
    "zf_": ("zh-CN", "female"),
    "zm_": ("zh-CN", "male"),
    "af_": ("en-US", "female"),
    "am_": ("en-US", "male"),
    "bf_": ("en-GB", "female"),
    "bm_": ("en-GB", "male"),
    "jf_": ("ja-JP", "female"),
    "jm_": ("ja-JP", "male"),
    "ef_": ("es-ES", "female"),
    "em_": ("es-ES", "male"),
    "ff_": ("fr-FR", "female"),
    "hf_": ("hi-IN", "female"),
    "hm_": ("hi-IN", "male"),
    "if_": ("it-IT", "female"),
    "im_": ("it-IT", "male"),
    "pf_": ("pt-BR", "female"),
    "pm_": ("pt-BR", "male"),
}

_VOICE_PREFIX_LANG: dict[str, str] = {
    "zf_": "cmn",
    "zm_": "cmn",
    "af_": "en-us",
    "am_": "en-us",
    "bf_": "en-gb",
    "bm_": "en-gb",
    "jf_": "ja",
    "jm_": "ja",
    "ef_": "es",
    "em_": "es",
    "ff_": "fr-fr",
    "hf_": "hi",
    "hm_": "hi",
    "if_": "it",
    "im_": "it",
    "pf_": "pt-br",
    "pm_": "pt-br",
}

_CHINESE_LANGS: set[str] = {"cmn", "zh", "zh-cn", "zh_cn", "z"}
_V11_ZH_VOICE_RE = re.compile(r"^z[fm]_\d+$", re.IGNORECASE)


def _is_chinese_lang(lang: str) -> bool:
    return (lang or "").strip().lower() in _CHINESE_LANGS


def _supports_kwarg(fn: Any, kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if kwarg_name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _supports_is_phonemes(create_fn: Any) -> bool:
    return _supports_kwarg(create_fn, "is_phonemes")


def _float_samples_to_wav(samples: Any, sample_rate: int) -> bytes:
    """Encode float32/float64 mono samples in [-1, 1] into 16-bit PCM WAV bytes."""
    if samples is None or len(samples) == 0:
        raise RuntimeError("Kokoro ONNX TTS generated empty audio.")

    if hasattr(samples, "clip") and hasattr(samples, "astype"):
        pcm_bytes = (samples.clip(-1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    else:
        pcm = bytearray()
        for sample in samples:
            clamped = max(-1.0, min(1.0, float(sample)))
            pcm.extend(struct.pack("<h", int(clamped * 32767.0)))
        pcm_bytes = bytes(pcm)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _infer_voice_meta(voice_id: str, provider_name: str) -> TTSVoice:
    preset = _PRESET_BY_ID.get(voice_id)
    if preset is not None:
        return preset
    language = "multilingual"
    gender = "neutral"
    prefix = voice_id[:3].lower()
    if prefix in _VOICE_PREFIX_META:
        language, gender = _VOICE_PREFIX_META[prefix]
    return TTSVoice(
        id=voice_id,
        name=voice_id,
        provider=provider_name,
        language=language,
        gender=gender,
        description=f"Kokoro ONNX voice ({voice_id})",
    )


def _infer_lang(voice_id: str, configured_lang: str) -> str:
    prefix = (voice_id or "").strip()[:3].lower()
    if prefix in _VOICE_PREFIX_LANG:
        return _VOICE_PREFIX_LANG[prefix]
    cleaned = (configured_lang or "").strip()
    if cleaned:
        return cleaned
    return "cmn"


class LocalKokoroTTSProvider(BaseTTSProvider):
    name = "local_kokoro_tts"
    label = "本地 Kokoro ONNX TTS"
    description = "Local offline Kokoro-82M neural TTS via kokoro-onnx"
    kind = "local"
    install_hint = "uv sync --extra local-kokoro"

    def __init__(self, config: LocalKokoroTTSConfig) -> None:
        self.config = config
        self._kokoro: Any = None
        self._model_key: tuple[str, str, str] | None = None
        self._zh_g2p: Any = None
        self._lock = threading.Lock()

    def _resolve_paths(self) -> tuple[Path | None, Path | None]:
        model_raw = (self.config.model_path or "").strip()
        voices_raw = (self.config.voices_path or "").strip()
        model_path = Path(model_raw).expanduser() if model_raw else None
        voices_path = Path(voices_raw).expanduser() if voices_raw else None
        return (
            model_path if model_path and model_path.is_file() else None,
            voices_path if voices_path and voices_path.is_file() else None,
        )

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Set tts.kokoro.enabled=true and model/voices paths to enable Kokoro TTS"
        if importlib.util.find_spec("kokoro_onnx") is None:
            return False, f"kokoro-onnx not installed. Install with: {self.install_hint}"
        model_path, voices_path = self._resolve_paths()
        if not model_path:
            return (
                False,
                "Set tts.kokoro.model_path to an existing Kokoro ONNX model file",
            )
        if not voices_path:
            return (
                False,
                "Set tts.kokoro.voices_path to an existing Kokoro voices file (e.g. voices-v1.0.bin)",
            )
        return True, None

    def _is_v11_zh_model(self) -> bool:
        model_lower = (self.config.model_path or "").lower()
        voices_lower = (self.config.voices_path or "").lower()
        return "v1.1" in model_lower or "v1.1" in voices_lower

    def _resolve_vocab_config(self, model_path: Path) -> Path | None:
        if not self._is_v11_zh_model():
            return None
        candidate = model_path.parent / "config.json"
        return candidate if candidate.is_file() else None

    def _get_kokoro(self) -> Any:
        with self._lock:
            model_path, voices_path = self._resolve_paths()
            if not model_path or not voices_path:
                raise RuntimeError("Kokoro ONNX model_path or voices_path file not found")
            vocab_path = self._resolve_vocab_config(model_path)
            vocab_str = str(vocab_path) if vocab_path is not None else ""
            key = (str(model_path), str(voices_path), vocab_str)
            if self._kokoro is not None and self._model_key == key:
                return self._kokoro
            from kokoro_onnx import Kokoro  # type: ignore[import-not-found]

            if vocab_path is not None and _supports_kwarg(Kokoro, "vocab_config"):
                self._kokoro = Kokoro(
                    str(model_path),
                    str(voices_path),
                    vocab_config=str(vocab_path),
                )
            else:
                self._kokoro = Kokoro(str(model_path), str(voices_path))
            self._model_key = key
            return self._kokoro

    def _get_zh_g2p(self) -> Any | None:
        with self._lock:
            if self._zh_g2p is not None:
                return self._zh_g2p
            try:
                from misaki import zh as misaki_zh  # type: ignore[import-not-found]
            except Exception:
                return None
            zh_g2p_cls = getattr(misaki_zh, "ZHG2P", None)
            if zh_g2p_cls is None:
                return None
            try:
                try:
                    self._zh_g2p = zh_g2p_cls(version="1.1")
                except TypeError:
                    self._zh_g2p = zh_g2p_cls()
            except Exception:
                return None
            return self._zh_g2p

    def _phonemize_zh(self, text: str, g2p: Any | None = None) -> str | None:
        resolved_g2p = g2p if g2p is not None else self._get_zh_g2p()
        if resolved_g2p is None:
            return None
        try:
            result = resolved_g2p(text)
        except Exception:
            return None
        phonemes = result[0] if isinstance(result, tuple) and result else result
        cleaned = str(phonemes or "").strip()
        return cleaned or None

    def _is_v11_zh_resource(self, voice_id: str) -> bool:
        if _V11_ZH_VOICE_RE.match(voice_id.strip()):
            return True
        return self._is_v11_zh_model()

    @staticmethod
    def _get_loaded_voice_ids(kokoro: Any) -> list[str]:
        getter = getattr(kokoro, "get_voices", None)
        if not callable(getter):
            return []
        try:
            raw_voices = getter()
        except Exception:
            return []
        if not raw_voices:
            return []
        voices: list[str] = []
        seen: set[str] = set()
        for vid in raw_voices:
            cleaned = str(vid).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                voices.append(cleaned)
        return voices

    def _resolve_voice_sync(
        self,
        kokoro: Any,
        explicit_voice: str,
    ) -> str:
        loaded = self._get_loaded_voice_ids(kokoro)
        if explicit_voice:
            if loaded and explicit_voice not in loaded:
                sample = ", ".join(loaded[:8])
                raise ValueError(
                    f"Unknown Kokoro voice '{explicit_voice}'. Available voices: {sample}"
                )
            return explicit_voice

        configured_default = (self.config.default_voice or "").strip()
        if configured_default and (not loaded or configured_default in loaded):
            return configured_default

        if loaded:
            lang_cfg = (self.config.lang or "").strip()
            prefer_zh = (
                _is_chinese_lang(lang_cfg)
                if lang_cfg
                else configured_default.lower().startswith(("zf_", "zm_"))
            )
            if prefer_zh:
                zh_voices = [v for v in loaded if v.lower().startswith(("zf_", "zm_"))]
                if zh_voices:
                    if configured_default.lower().startswith("zm_"):
                        zm_voices = [v for v in zh_voices if v.lower().startswith("zm_")]
                        if zm_voices:
                            return zm_voices[0]
                    elif configured_default.lower().startswith("zf_"):
                        zf_voices = [v for v in zh_voices if v.lower().startswith("zf_")]
                        if zf_voices:
                            return zf_voices[0]
                    return zh_voices[0]
            return loaded[0]

        return configured_default or "zf_xiaobei"

    def _list_loaded_voices_sync(self) -> list[TTSVoice]:
        kokoro = self._get_kokoro()
        loaded = self._get_loaded_voice_ids(kokoro)
        if not loaded:
            return list(KOKORO_PRESET_VOICES)
        return [_infer_voice_meta(vid, self.name) for vid in loaded]

    async def list_voices(self) -> list[TTSVoice]:
        ok, _ = self.is_available()
        if not ok:
            return list(KOKORO_PRESET_VOICES)
        try:
            return await asyncio.to_thread(self._list_loaded_voices_sync)
        except Exception:
            return list(KOKORO_PRESET_VOICES)

    def _generate_wav_sync(
        self,
        text: str,
        explicit_voice: str,
        speed: float,
    ) -> tuple[bytes, str]:
        kokoro = self._get_kokoro()
        chosen_voice = self._resolve_voice_sync(kokoro, explicit_voice)
        lang = _infer_lang(chosen_voice, self.config.lang)

        is_v11_zh = _is_chinese_lang(lang) and self._is_v11_zh_resource(chosen_voice)
        if is_v11_zh:
            g2p = self._get_zh_g2p()
            if g2p is None:
                raise RuntimeError(
                    "Kokoro v1.1 Chinese synthesis requires 'misaki' Chinese G2P "
                    "(misaki[zh] / misaki-fork[zh]). "
                    f"Install with: {self.install_hint}"
                )
            if _supports_is_phonemes(kokoro.create):
                phonemes = self._phonemize_zh(text, g2p=g2p)
                if phonemes:
                    samples, sample_rate = kokoro.create(
                        phonemes,
                        voice=chosen_voice,
                        speed=speed,
                        is_phonemes=True,
                    )
                    return _float_samples_to_wav(samples, int(sample_rate)), chosen_voice

        samples, sample_rate = kokoro.create(text, voice=chosen_voice, speed=speed, lang=lang)
        return _float_samples_to_wav(samples, int(sample_rate)), chosen_voice

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_kokoro_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        explicit_voice = (voice or "").strip()
        raw_speed = float(speed)
        effective_speed = (
            raw_speed if abs(raw_speed - 1.0) >= 1e-6 else float(self.config.speed or 1.0)
        )
        effective_speed = max(0.5, min(2.0, effective_speed))

        t0 = time.monotonic()
        wav_bytes, chosen_voice = await asyncio.to_thread(
            self._generate_wav_sync,
            text,
            explicit_voice,
            effective_speed,
        )
        final_bytes = await transcode_audio(wav_bytes, "wav", fmt)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return TTSResult(
            audio_bytes=final_bytes,
            media_type=MEDIA_TYPES[fmt],
            format=fmt,
            provider=self.name,
            voice=chosen_voice,
            latency_ms=latency_ms,
        )
