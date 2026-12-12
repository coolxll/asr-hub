"""Optional local streaming ASR provider via sherpa-onnx OnlineRecognizer (lazy imported)."""

from __future__ import annotations

import array
import importlib.util
import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from asr_hub.config import LocalSherpaStreamingConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider

_SUPPORTED_MODEL_TYPES = ("auto", "transducer", "paraformer", "zipformer2_ctc")
_TAIL_PADDING_SECONDS = 0.66


def _pcm16_to_floats(pcm_bytes: bytes) -> list[float]:
    """Convert little-endian 16-bit mono PCM bytes to normalized [-1.0, 1.0] floats."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len <= 0:
        return []
    pcm_i16 = array.array("h")
    pcm_i16.frombytes(pcm_bytes[:usable_len])
    if sys.byteorder != "little":
        pcm_i16.byteswap()
    return [s / 32768.0 for s in pcm_i16]


def _find_onnx(base: Path, role: str) -> Path | None:
    """Find an ONNX file for a given role, preferring exact and int8 quantized files."""
    for exact in (f"{role}.int8.onnx", f"{role}.onnx"):
        candidate = base / exact
        if candidate.is_file():
            return candidate
    matches = [p for p in base.glob(f"{role}*.onnx") if p.is_file()]
    if not matches:
        return None
    matches.sort(key=lambda p: (0 if p.name.endswith(".int8.onnx") else 1, len(p.name), p.name))
    return matches[0]


def _decode_available(recognizer: Any, stream: Any) -> None:
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)


def _extract_stream_text(recognizer: Any, stream: Any) -> str:
    res = recognizer.get_result(stream)
    if isinstance(res, str):
        return res.strip()
    return str(getattr(res, "text", res)).strip()


class LocalSherpaStreamingProvider(BaseASRProvider):
    name = "local_sherpa_streaming"
    label = "本地流式 Sherpa-ONNX (Paraformer / Zipformer)"
    description = (
        "Local streaming Paraformer / Zipformer / Transducer / CTC via sherpa-onnx "
        "(optional extra: local-sensevoice)"
    )
    kind = "local"
    supports_streaming = True
    install_hint = "uv sync --extra local-sensevoice"

    def __init__(self, config: LocalSherpaStreamingConfig) -> None:
        self.config = config
        self._recognizer: Any = None
        self._model_key: tuple[str, str, int, str] | None = None
        self._resolved_model_type: str | None = None
        self._lock = threading.Lock()

    def _resolve_model_files(self) -> tuple[str | None, dict[str, Path] | None, str | None]:
        requested_type = (self.config.model_type or "auto").strip().lower()
        if requested_type not in _SUPPORTED_MODEL_TYPES:
            return (
                None,
                None,
                f"Unsupported local_sherpa_streaming.model_type '{self.config.model_type}'. "
                f"Expected one of: {', '.join(_SUPPORTED_MODEL_TYPES)}",
            )

        if not self.config.model_dir:
            return (
                None,
                None,
                "Set local_sherpa_streaming.model_dir to a directory containing tokens.txt and ONNX streaming model files",
            )

        base = Path(self.config.model_dir).expanduser()
        if not base.is_dir():
            return (
                None,
                None,
                f"local_sherpa_streaming.model_dir does not exist: {base}",
            )

        tokens = base / "tokens.txt"
        if not tokens.is_file():
            return (
                None,
                None,
                f"Missing tokens.txt in local_sherpa_streaming.model_dir: {base}",
            )

        encoder = _find_onnx(base, "encoder")
        decoder = _find_onnx(base, "decoder")
        joiner = _find_onnx(base, "joiner")
        ctc_model = _find_onnx(base, "model")

        if requested_type == "transducer":
            missing = [
                role
                for role, path in (("encoder", encoder), ("decoder", decoder), ("joiner", joiner))
                if path is None
            ]
            if missing:
                return (
                    None,
                    None,
                    f"Transducer model in {base} is missing ONNX file(s): {', '.join(missing)}",
                )
            assert encoder is not None and decoder is not None and joiner is not None
            return (
                "transducer",
                {"tokens": tokens, "encoder": encoder, "decoder": decoder, "joiner": joiner},
                None,
            )

        if requested_type == "paraformer":
            missing = [
                role
                for role, path in (("encoder", encoder), ("decoder", decoder))
                if path is None
            ]
            if missing:
                return (
                    None,
                    None,
                    f"Paraformer model in {base} is missing ONNX file(s): {', '.join(missing)}",
                )
            assert encoder is not None and decoder is not None
            return (
                "paraformer",
                {"tokens": tokens, "encoder": encoder, "decoder": decoder},
                None,
            )

        if requested_type == "zipformer2_ctc":
            if ctc_model is None:
                all_onnx = sorted(p for p in base.glob("*.onnx") if p.is_file())
                if len(all_onnx) == 1:
                    ctc_model = all_onnx[0]
            if ctc_model is None:
                return (
                    None,
                    None,
                    f"Zipformer2 CTC model in {base} is missing model.onnx (or model.int8.onnx)",
                )
            return "zipformer2_ctc", {"tokens": tokens, "model": ctc_model}, None

        # Auto-detection: transducer -> paraformer -> zipformer2_ctc
        if encoder is not None and decoder is not None and joiner is not None:
            return (
                "transducer",
                {"tokens": tokens, "encoder": encoder, "decoder": decoder, "joiner": joiner},
                None,
            )
        if encoder is not None and decoder is not None:
            return (
                "paraformer",
                {"tokens": tokens, "encoder": encoder, "decoder": decoder},
                None,
            )
        if ctc_model is not None:
            return "zipformer2_ctc", {"tokens": tokens, "model": ctc_model}, None

        return (
            None,
            None,
            f"Could not detect streaming ONNX model files in {base} "
            "(expected encoder/decoder/joiner, encoder/decoder, or model.onnx alongside tokens.txt)",
        )

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "local_sherpa_streaming is disabled in config"
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, f"sherpa-onnx not installed. Install with: {self.install_hint}"
        model_type, files, reason = self._resolve_model_files()
        if not model_type or not files:
            return False, reason or "Streaming Sherpa-ONNX model files not found"
        return True, None

    def _get_recognizer(self) -> tuple[Any, str]:
        key = (
            self.config.model_dir,
            self.config.model_type,
            self.config.num_threads,
            self.config.decoding_method,
        )
        with self._lock:
            if (
                self._recognizer is not None
                and self._model_key == key
                and self._resolved_model_type is not None
            ):
                return self._recognizer, self._resolved_model_type

            model_type, files, reason = self._resolve_model_files()
            if not model_type or not files:
                raise RuntimeError(reason or "Streaming Sherpa-ONNX model files not found")

            import sherpa_onnx  # type: ignore[import-not-found]

            if model_type == "transducer":
                recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(files["tokens"]),
                    encoder=str(files["encoder"]),
                    decoder=str(files["decoder"]),
                    joiner=str(files["joiner"]),
                    num_threads=self.config.num_threads,
                    decoding_method=self.config.decoding_method,
                )
            elif model_type == "paraformer":
                recognizer = sherpa_onnx.OnlineRecognizer.from_paraformer(
                    tokens=str(files["tokens"]),
                    encoder=str(files["encoder"]),
                    decoder=str(files["decoder"]),
                    num_threads=self.config.num_threads,
                    decoding_method=self.config.decoding_method,
                )
            elif model_type == "zipformer2_ctc":
                recognizer = sherpa_onnx.OnlineRecognizer.from_zipformer2_ctc(
                    tokens=str(files["tokens"]),
                    model=str(files["model"]),
                    num_threads=self.config.num_threads,
                )
            else:
                raise RuntimeError(f"Unsupported streaming model type: {model_type}")

            self._recognizer = recognizer
            self._model_key = key
            self._resolved_model_type = model_type
            return recognizer, model_type

    @staticmethod
    def _flush_stream(recognizer: Any, stream: Any, sample_rate: int) -> str:
        tail_samples = [0.0] * max(1, int(sample_rate * _TAIL_PADDING_SECONDS))
        stream.accept_waveform(sample_rate, tail_samples)
        if hasattr(stream, "input_finished"):
            stream.input_finished()
        _decode_available(recognizer, stream)
        return _extract_stream_text(recognizer, stream)

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_sherpa_streaming is unavailable")

        t0 = time.monotonic()
        recognizer, model_type = self._get_recognizer()
        stream = recognizer.create_stream()

        samples = _pcm16_to_floats(pcm_bytes)
        if samples:
            stream.accept_waveform(sample_rate, samples)
            _decode_available(recognizer, stream)

        text = self._flush_stream(recognizer, stream, sample_rate)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(
            text=text,
            provider=self.name,
            latency_ms=latency_ms,
            extra={"model_type": model_type},
        )

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        cancel = cancel_event or threading.Event()
        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_sherpa_streaming is unavailable")

        t0 = time.monotonic()
        idle_timeout = max(0.05, float(timeout))
        recognizer, model_type = self._get_recognizer()
        stream = recognizer.create_stream()
        idle_deadline = time.monotonic() + idle_timeout

        last_emitted = ""
        leftover = b""
        eof = False

        while not cancel.is_set():
            remaining = idle_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"{self.name} streaming timed out after {timeout}s without audio"
                )

            try:
                item = audio_queue.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue

            if item is None:
                eof = True
                break
            if not item:
                continue

            idle_deadline = time.monotonic() + idle_timeout

            data = leftover + item
            usable_len = len(data) - (len(data) % 2)
            leftover = data[usable_len:]
            if usable_len <= 0:
                continue

            samples = _pcm16_to_floats(data[:usable_len])
            if not samples:
                continue

            stream.accept_waveform(sample_rate, samples)
            _decode_available(recognizer, stream)
            idle_deadline = time.monotonic() + idle_timeout
            current = _extract_stream_text(recognizer, stream)
            if current and current != last_emitted and not cancel.is_set():
                last_emitted = current
                try:
                    on_partial(current)
                except Exception:
                    pass

        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        if not eof:
            raise RuntimeError(f"{self.name} stream ended before EOF")

        final_text = self._flush_stream(recognizer, stream, sample_rate)
        if final_text and final_text != last_emitted and not cancel.is_set():
            last_emitted = final_text
            try:
                on_partial(final_text)
            except Exception:
                pass

        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(
            text=final_text,
            provider=self.name,
            latency_ms=latency_ms,
            extra={"model_type": model_type},
        )
