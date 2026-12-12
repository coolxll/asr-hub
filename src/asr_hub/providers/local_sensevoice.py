"""Optional local CPU-friendly SenseVoice ONNX provider via sherpa-onnx (lazy imported)."""

from __future__ import annotations

import array
import importlib.util
import threading
import time
from pathlib import Path
from typing import Any

from asr_hub.config import LocalSenseVoiceConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider


class LocalSenseVoiceProvider(BaseASRProvider):
    name = "local_sensevoice"
    label = "本地 SenseVoice (sherpa-onnx)"
    description = "Local CPU SenseVoiceSmall ONNX via sherpa-onnx (optional extra: local-sensevoice)"
    kind = "local"
    install_hint = "uv sync --extra local-sensevoice"

    def __init__(self, config: LocalSenseVoiceConfig) -> None:
        self.config = config
        self._recognizer: Any = None
        self._model_key: tuple[str, str, bool, int] | None = None
        self._lock = threading.Lock()

    def _resolve_model_files(self) -> tuple[Path | None, Path | None]:
        if not self.config.model_dir:
            return None, None
        base = Path(self.config.model_dir).expanduser()
        if not base.is_dir():
            return None, None
        tokens = base / "tokens.txt"
        model_candidates = [base / "model.int8.onnx", base / "model.onnx"]
        model = next((p for p in model_candidates if p.is_file()), None)
        return (model, tokens if tokens.is_file() else None)

    def is_available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, f"sherpa-onnx not installed. Install with: {self.install_hint}"
        model, tokens = self._resolve_model_files()
        if not model or not tokens:
            return (
                False,
                "Set local_sensevoice.model_dir to a directory containing model.int8.onnx (or model.onnx) and tokens.txt",
            )
        return True, None

    def _get_recognizer(self) -> Any:
        key = (
            self.config.model_dir,
            self.config.language,
            self.config.use_itn,
            self.config.num_threads,
        )
        with self._lock:
            if self._recognizer is not None and self._model_key == key:
                return self._recognizer
            model, tokens = self._resolve_model_files()
            if not model or not tokens:
                raise RuntimeError("SenseVoice ONNX model files not found")
            import sherpa_onnx  # type: ignore[import-not-found]

            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model),
                tokens=str(tokens),
                num_threads=self.config.num_threads,
                language=self.config.language,
                use_itn=self.config.use_itn,
            )
            self._model_key = key
            return self._recognizer

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_sensevoice is unavailable")

        t0 = time.monotonic()
        recognizer = self._get_recognizer()
        pcm_i16 = array.array("h")
        pcm_i16.frombytes(pcm_bytes)
        samples = [s / 32768.0 for s in pcm_i16]

        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        recognizer.decode_stream(stream)
        text = str(stream.result.text).strip()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(text=text, provider=self.name, latency_ms=latency_ms)
