"""Optional local FunASR provider (SenseVoiceSmall / Paraformer-zh, lazy imported)."""

from __future__ import annotations

import importlib.util
import os
import tempfile
import threading
import time
import wave
from typing import Any

from asr_hub.config import LocalFunASRConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider


class LocalFunASRProvider(BaseASRProvider):
    name = "local_funasr"
    label = "本地 FunASR (SenseVoice / Paraformer)"
    description = "Local FunASR (iic/SenseVoiceSmall or paraformer-zh, optional extra: local-funasr)"
    kind = "local"
    install_hint = "uv sync --extra local-funasr"

    def __init__(self, config: LocalFunASRConfig) -> None:
        self.config = config
        self._model: Any = None
        self._model_key: tuple[str, str, str, str] | None = None
        self._lock = threading.Lock()

    def is_available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("funasr") is None:
            return False, f"funasr not installed. Install with: {self.install_hint}"
        return True, None

    def _get_model(self) -> Any:
        key = (
            self.config.model,
            self.config.device,
            self.config.hub,
            self.config.vad_model,
        )
        with self._lock:
            if self._model is not None and self._model_key == key:
                return self._model
            from funasr import AutoModel  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {
                "model": self.config.model,
                "device": self.config.device,
                "hub": self.config.hub,
                "disable_update": True,
            }
            if self.config.vad_model:
                kwargs["vad_model"] = self.config.vad_model
            self._model = AutoModel(**kwargs)
            self._model_key = key
            return self._model

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_funasr is unavailable")

        t0 = time.monotonic()
        model = self._get_model()

        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            with wave.open(tmp_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm_bytes)

            res = model.generate(
                input=tmp_path,
                cache={},
                language=self.config.language,
                use_itn=self.config.use_itn,
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        raw_text = ""
        if isinstance(res, list) and res and isinstance(res[0], dict):
            raw_text = str(res[0].get("text", ""))
        elif isinstance(res, dict):
            raw_text = str(res.get("text", ""))

        text = raw_text
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess  # type: ignore[import-not-found]

            text = rich_transcription_postprocess(raw_text)
        except Exception:
            pass

        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(
            text=text.strip(),
            raw_text=raw_text.strip() if raw_text and raw_text != text else None,
            provider=self.name,
            latency_ms=latency_ms,
            extra={"model": self.config.model},
        )
