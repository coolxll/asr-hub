"""Lazy-loaded sherpa-onnx speaker diarization and embedding extractor."""

from __future__ import annotations

import importlib.util
import threading
from typing import TYPE_CHECKING, Any

from asr_hub.diarization.base import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    DiarizationOptions,
    SpeakerTurn,
    l2_normalize,
)
from asr_hub.diarization.models import find_diarization_models, resolve_diarization_model_dir

if TYPE_CHECKING:
    from asr_hub.config import DiarizationConfig


def _check_sherpa_deps() -> tuple[bool, str | None]:
    missing: list[str] = []
    if importlib.util.find_spec("sherpa_onnx") is None:
        missing.append("sherpa-onnx")
    if importlib.util.find_spec("numpy") is None:
        missing.append("numpy")
    if missing:
        return (
            False,
            f"Missing optional diarization dependencies ({', '.join(missing)}). "
            "Install with: pip install 'asr-hub[diarize]'",
        )
    return True, None


class SherpaOnnxDiarizer(BaseDiarizer):
    """Offline speaker diarization backed by sherpa-onnx (pyannote-seg + CAM++)."""

    name = "sherpa_onnx"

    def __init__(self, config: DiarizationConfig) -> None:
        self.config = config
        self._lock = threading.Lock()

    def is_available(self) -> tuple[bool, str | None]:
        deps_ok, dep_reason = _check_sherpa_deps()
        if not deps_ok:
            return False, dep_reason

        model_dir = resolve_diarization_model_dir(self.config)
        paths = find_diarization_models(model_dir, self.config)
        if not paths.is_complete:
            missing_parts = []
            if not paths.has_segmentation:
                missing_parts.append("segmentation ONNX")
            if not paths.has_embedding:
                missing_parts.append("embedding ONNX")
            return (
                False,
                f"Missing diarization models ({', '.join(missing_parts)}) in {model_dir}. "
                "Run 'asr-hub download-diarization-models' or mount ONNX models.",
            )
        return True, None

    def diarize(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        options: DiarizationOptions | None = None,
    ) -> list[SpeakerTurn]:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "SherpaOnnxDiarizer is unavailable.")
        if not pcm_bytes:
            return []

        import numpy as np  # type: ignore[import-not-found]
        import sherpa_onnx  # type: ignore[import-not-found]

        paths = find_diarization_models(config=self.config)
        assert paths.segmentation_model is not None and paths.embedding_model is not None

        opts = options or DiarizationOptions()
        num_clusters = int(opts.num_speakers) if (opts.num_speakers and opts.num_speakers > 0) else -1
        threshold = (
            float(opts.threshold)
            if opts.threshold is not None
            else float(self.config.offline_threshold)
        )

        seg_cfg = sherpa_onnx.OfflineSpeakerSegmentationConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(paths.segmentation_model),
            ),
            num_threads=max(1, int(self.config.num_threads)),
            provider=self.config.provider or "cpu",
        )
        emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(paths.embedding_model),
            num_threads=max(1, int(self.config.num_threads)),
            provider=self.config.provider or "cpu",
        )
        cluster_cfg = sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters,
            threshold=threshold,
        )
        sd_cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=seg_cfg,
            embedding=emb_cfg,
            clustering=cluster_cfg,
            min_duration_on=float(self.config.min_duration_on),
            min_duration_off=float(self.config.min_duration_off),
        )

        # Ensure even byte count for int16 PCM
        n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if n_bytes <= 0:
            return []
        samples = np.frombuffer(pcm_bytes[:n_bytes], dtype=np.int16).astype(np.float32) / 32768.0

        with self._lock:
            sd = sherpa_onnx.OfflineSpeakerDiarization(sd_cfg)
            if sample_rate != sd.sample_rate:
                # Audio in asr-hub is normalized to 16kHz, which matches pyannote/CAM++.
                pass
            result = sd.process(samples)

        raw_segments = result.sort_by_start_time() if hasattr(result, "sort_by_start_time") else list(result)
        turns: list[SpeakerTurn] = []
        for seg in raw_segments:
            spk_idx = int(getattr(seg, "speaker", 0))
            start_s = float(getattr(seg, "start", 0.0))
            end_s = float(getattr(seg, "end", start_s))
            if end_s <= start_s:
                continue
            turns.append(
                SpeakerTurn(
                    start_s=start_s,
                    end_s=end_s,
                    speaker_id=f"SPEAKER_{spk_idx + 1:02d}",
                    confidence="high",
                )
            )
        return turns


class SherpaOnnxSpeakerEmbedder(BaseSpeakerEmbedder):
    """Speaker embedding extractor backed by sherpa-onnx CAM++ ONNX."""

    name = "sherpa_onnx"

    def __init__(self, config: DiarizationConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._extractor: Any = None
        self._loaded_model_path: str = ""

    def is_available(self) -> tuple[bool, str | None]:
        deps_ok, dep_reason = _check_sherpa_deps()
        if not deps_ok:
            return False, dep_reason

        model_dir = resolve_diarization_model_dir(self.config)
        paths = find_diarization_models(model_dir, self.config)
        if not paths.has_embedding:
            return (
                False,
                f"Missing speaker embedding ONNX model in {model_dir}. "
                "Run 'asr-hub download-diarization-models' or mount ONNX models.",
            )
        return True, None

    def _get_extractor(self) -> Any:
        paths = find_diarization_models(config=self.config)
        if not paths.has_embedding or paths.embedding_model is None:
            raise RuntimeError("Speaker embedding ONNX model not found.")
        model_str = str(paths.embedding_model)
        if self._extractor is not None and self._loaded_model_path == model_str:
            return self._extractor

        import sherpa_onnx  # type: ignore[import-not-found]

        emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=model_str,
            num_threads=max(1, int(self.config.num_threads)),
            provider=self.config.provider or "cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(emb_cfg)
        self._loaded_model_path = model_str
        return self._extractor

    def extract_embedding(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> list[float] | None:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "SherpaOnnxSpeakerEmbedder is unavailable.")
        n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
        if n_bytes <= 0:
            return None

        import numpy as np  # type: ignore[import-not-found]

        samples = np.frombuffer(pcm_bytes[:n_bytes], dtype=np.int16).astype(np.float32) / 32768.0
        with self._lock:
            extractor = self._get_extractor()
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate, samples)
            stream.input_finished()
            if not extractor.is_ready(stream):
                return None
            vec = extractor.compute(stream)
        return l2_normalize([float(x) for x in vec])
