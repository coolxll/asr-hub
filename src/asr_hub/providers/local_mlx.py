"""Optional local Apple Silicon MLX ASR provider (mlx-whisper / mlx-audio, lazy imported)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import platform
import sys
import tempfile
import threading
import time
import wave
from typing import Any

from asr_hub.config import LocalMLXConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider

_SUPPORTED_BACKENDS = ("auto", "mlx_whisper", "mlx_audio")


def _write_temp_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> str:
    tmp_path = ""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise
    return tmp_path


def _extract_result_text(result: Any) -> tuple[str, str | None]:
    if isinstance(result, str):
        return result.strip(), None
    if isinstance(result, dict):
        text = str(result.get("text", "")).strip()
        lang = result.get("language")
        return text, str(lang) if lang is not None else None
    text = str(getattr(result, "text", "")).strip()
    lang = getattr(result, "language", None)
    return text, str(lang) if lang is not None else None


def _filter_supported_kwargs(func: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pass only kwargs accepted by `func`, or all kwargs if `func` accepts `**kwargs`."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return dict(candidate_kwargs)

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


class LocalMLXProvider(BaseASRProvider):
    name = "local_mlx"
    label = "本地 MLX (Apple Silicon)"
    description = (
        "Local Apple Silicon ASR via mlx-whisper or mlx-audio (optional extra: local-mlx)"
    )
    kind = "local"
    supports_streaming = False
    install_hint = "uv sync --extra local-mlx"

    def __init__(self, config: LocalMLXConfig, glossary_prompt: str | None = None) -> None:
        self.config = config
        self.glossary_prompt = glossary_prompt
        self._lock = threading.Lock()
        self._mlx_audio_model: Any = None
        self._mlx_audio_model_id: str | None = None

    @staticmethod
    def _is_apple_silicon() -> bool:
        return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}

    def _resolve_backend(self) -> tuple[str | None, str | None]:
        requested = (self.config.backend or "auto").strip().lower()
        if requested not in _SUPPORTED_BACKENDS:
            return (
                None,
                f"Unsupported local_mlx.backend '{self.config.backend}'. "
                f"Expected one of: {', '.join(_SUPPORTED_BACKENDS)}",
            )

        has_whisper = importlib.util.find_spec("mlx_whisper") is not None
        has_audio = importlib.util.find_spec("mlx_audio") is not None

        if requested == "mlx_whisper":
            if has_whisper:
                return "mlx_whisper", None
            return None, f"mlx-whisper not installed. Install with: {self.install_hint}"

        if requested == "mlx_audio":
            if has_audio:
                return "mlx_audio", None
            return None, f"mlx-audio not installed. Install with: {self.install_hint}"

        if has_whisper:
            return "mlx_whisper", None
        if has_audio:
            return "mlx_audio", None
        return (
            None,
            f"Neither mlx-whisper nor mlx-audio is installed. Install with: {self.install_hint}",
        )

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "local_mlx is disabled in config"
        if not self._is_apple_silicon():
            return False, "local_mlx requires Apple Silicon macOS (darwin/arm64)"
        backend, reason = self._resolve_backend()
        if not backend:
            return False, reason or f"MLX backend unavailable. Install with: {self.install_hint}"
        return True, None

    def _transcribe_mlx_whisper(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        model: str,
        language: str,
        prompt: str,
    ) -> tuple[str, str | None]:
        mlx_whisper = importlib.import_module("mlx_whisper")

        kwargs: dict[str, Any] = {"path_or_hf_repo": model}
        if language:
            kwargs["language"] = language
        if prompt:
            kwargs["initial_prompt"] = prompt

        tmp_path = ""
        try:
            audio_input: Any = None
            if sample_rate == 16000:
                try:
                    import numpy as np  # type: ignore[import-not-found]

                    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
                    audio_input = (
                        np.frombuffer(pcm_bytes[:usable_len], dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )
                except ImportError:
                    audio_input = None

            if audio_input is None:
                tmp_path = _write_temp_wav(pcm_bytes, sample_rate=sample_rate)
                audio_input = tmp_path

            with self._lock:
                res = mlx_whisper.transcribe(audio_input, **kwargs)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return _extract_result_text(res)

    def _transcribe_mlx_audio(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
        model: str,
        language: str,
        prompt: str,
    ) -> tuple[str, str | None]:
        mlx_audio = importlib.import_module("mlx_audio")

        stt_mod: Any = None
        stt_utils: Any = None
        stt_generate: Any = None
        try:
            stt_mod = importlib.import_module("mlx_audio.stt")
        except ImportError:
            stt_mod = getattr(mlx_audio, "stt", None)
        try:
            stt_utils = importlib.import_module("mlx_audio.stt.utils")
        except ImportError:
            stt_utils = getattr(stt_mod, "utils", None) if stt_mod is not None else None
        try:
            stt_generate = importlib.import_module("mlx_audio.stt.generate")
        except ImportError:
            stt_generate = getattr(stt_mod, "generate", None) if stt_mod is not None else None

        loader: Any = None
        for mod in (stt_mod, stt_utils):
            if mod is None:
                continue
            for attr in ("load_model", "load"):
                candidate = getattr(mod, attr, None)
                if callable(candidate):
                    loader = candidate
                    break
            if loader is not None:
                break

        extra_opts: dict[str, Any] = {}
        if language:
            extra_opts["language"] = language
        if prompt:
            extra_opts["initial_prompt"] = prompt

        tmp_path = _write_temp_wav(pcm_bytes, sample_rate=sample_rate)
        try:
            with self._lock:
                if loader is not None:
                    if self._mlx_audio_model is None or self._mlx_audio_model_id != model:
                        self._mlx_audio_model = loader(model)
                        self._mlx_audio_model_id = model
                    gen_fn = self._mlx_audio_model.generate
                    call_kwargs = _filter_supported_kwargs(gen_fn, extra_opts)
                    res = gen_fn(tmp_path, **call_kwargs)
                elif stt_mod is not None and callable(getattr(stt_mod, "transcribe", None)):
                    fn = stt_mod.transcribe
                    call_kwargs = _filter_supported_kwargs(fn, {"model": model, **extra_opts})
                    res = fn(tmp_path, **call_kwargs)
                elif callable(getattr(mlx_audio, "transcribe", None)):
                    fn = mlx_audio.transcribe
                    call_kwargs = _filter_supported_kwargs(fn, {"model": model, **extra_opts})
                    res = fn(tmp_path, **call_kwargs)
                elif stt_generate is not None and callable(
                    getattr(stt_generate, "generate_transcription", None)
                ):
                    with tempfile.TemporaryDirectory() as out_dir:
                        fn = stt_generate.generate_transcription
                        call_kwargs = _filter_supported_kwargs(
                            fn,
                            {
                                "model": model,
                                "audio": tmp_path,
                                "audio_path": tmp_path,
                                "output_path": os.path.join(out_dir, "transcript"),
                                **extra_opts,
                            },
                        )
                        if "audio" in call_kwargs and "audio_path" in call_kwargs:
                            call_kwargs.pop("audio_path", None)
                        res = fn(**call_kwargs)
                else:
                    raise RuntimeError(
                        "Unsupported mlx_audio installation: expected mlx_audio.stt.load_model/load, "
                        "mlx_audio.stt.transcribe, mlx_audio.transcribe, or "
                        "mlx_audio.stt.generate.generate_transcription"
                    )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return _extract_result_text(res)

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
        initial_prompt: str | None = None,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_mlx is unavailable")
        if not pcm_bytes:
            return ASRResult(text="", provider=self.name, latency_ms=0)

        backend, reason = self._resolve_backend()
        if not backend:
            raise RuntimeError(reason or "local_mlx backend is unavailable")

        t0 = time.monotonic()
        model = (self.config.model or "mlx-community/whisper-large-v3-turbo").strip()
        language = (self.config.language or "").strip()
        prompt = (initial_prompt or self.config.initial_prompt or self.glossary_prompt or "").strip()

        if backend == "mlx_whisper":
            text, detected_lang = self._transcribe_mlx_whisper(
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                model=model,
                language=language,
                prompt=prompt,
            )
        else:
            text, detected_lang = self._transcribe_mlx_audio(
                pcm_bytes=pcm_bytes,
                sample_rate=sample_rate,
                model=model,
                language=language,
                prompt=prompt,
            )

        latency_ms = int((time.monotonic() - t0) * 1000)
        extra: dict[str, Any] = {
            "backend": backend,
            "model": model,
        }
        if detected_lang is not None:
            extra["language"] = detected_lang
        return ASRResult(
            text=text,
            provider=self.name,
            latency_ms=latency_ms,
            extra=extra,
        )
