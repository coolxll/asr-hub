"""Optional local CPU offline TTS provider via sherpa-onnx (lazy imported)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any

from asr_hub.config import TTSConfig
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, transcode_audio


class LocalSherpaTTSProvider(BaseTTSProvider):
    name = "local_sherpa_tts"
    label = "本地 Sherpa-ONNX TTS"
    description = "Local offline CPU TTS via sherpa-onnx (VITS/Kokoro/Matcha ONNX models)"
    kind = "local"
    install_hint = "uv sync --extra local-sensevoice"

    def __init__(self, config: TTSConfig) -> None:
        self.config = config
        self._tts: Any = None
        self._model_dir_key: str = ""
        self._lock = threading.Lock()

    def _resolve_model_files(self) -> tuple[Path | None, Path | None, Path | None, Path | None]:
        if not self.config.local_sherpa_model_dir:
            return None, None, None, None
        base = Path(self.config.local_sherpa_model_dir).expanduser()
        if not base.is_dir():
            return None, None, None, None
        tokens = base / "tokens.txt"
        onnx_files = sorted(base.glob("*.onnx"))
        model = onnx_files[0] if onnx_files else None
        lexicon = base / "lexicon.txt" if (base / "lexicon.txt").is_file() else None
        data_dir = base / "espeak-ng-data" if (base / "espeak-ng-data").is_dir() else None
        return (model, tokens if tokens.is_file() else None, lexicon, data_dir)

    def is_available(self) -> tuple[bool, str | None]:
        if importlib.util.find_spec("sherpa_onnx") is None:
            return False, f"sherpa-onnx not installed. Install with: {self.install_hint}"
        model, tokens, _, _ = self._resolve_model_files()
        if not model or not tokens:
            return (
                False,
                "Set tts.local_sherpa_model_dir to a directory containing a VITS *.onnx model and tokens.txt",
            )
        return True, None

    def _get_tts(self) -> Any:
        with self._lock:
            if self._tts is not None and self._model_dir_key == self.config.local_sherpa_model_dir:
                return self._tts
            model, tokens, lexicon, data_dir = self._resolve_model_files()
            if not model or not tokens:
                raise RuntimeError("Sherpa-ONNX TTS model files not found")
            import sherpa_onnx  # type: ignore[import-not-found]

            vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model),
                tokens=str(tokens),
                lexicon=str(lexicon) if lexicon else "",
                data_dir=str(data_dir) if data_dir else "",
            )
            tts_cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=vits_cfg,
                    provider="cpu",
                    num_threads=4,
                )
            )
            self._tts = sherpa_onnx.OfflineTts(tts_cfg)
            self._model_dir_key = self.config.local_sherpa_model_dir
            return self._tts

    async def list_voices(self) -> list[TTSVoice]:
        return [
            TTSVoice(
                id="sherpa-0",
                name="本地 Sherpa 默认音色 (sid=0)",
                provider=self.name,
                language="zh-CN",
                gender="neutral",
                description="Offline sherpa-onnx speaker 0 (pass sherpa-<sid> for multi-speaker models)",
            )
        ]

    @staticmethod
    def _parse_sid(voice: str | None) -> int:
        if not voice:
            return 0
        raw = voice.strip()
        if raw.startswith("sherpa-"):
            raw = raw[len("sherpa-") :]
        try:
            return max(0, int(raw))
        except ValueError:
            return 0

    def _generate_wav_sync(self, text: str, sid: int, speed: float) -> bytes:
        tts = self._get_tts()
        audio = tts.generate(text, sid=sid, speed=float(speed))
        samples = audio.samples
        sample_rate = int(audio.sample_rate)
        if not samples:
            raise RuntimeError("Sherpa-ONNX TTS generated empty audio.")

        pcm = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, float(s)))
            pcm.extend(struct.pack("<h", int(clamped * 32767.0)))

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(pcm))
        return buf.getvalue()

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "local_sherpa_tts is unavailable")

        fmt = response_format.lower().strip()
        if fmt not in MEDIA_TYPES:
            raise ValueError(f"Unsupported response_format '{response_format}'")

        sid = self._parse_sid(voice)
        chosen_voice = f"sherpa-{sid}"

        t0 = time.monotonic()
        wav_bytes = await asyncio.to_thread(self._generate_wav_sync, text, sid, speed)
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
