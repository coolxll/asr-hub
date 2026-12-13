"""Speaker diarization subsystem for ASR Hub."""

from asr_hub.diarization.base import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    DiarizationOptions,
    DiarizedSegment,
    OnlineSpeakerMatch,
    SpeakerTurn,
    align_offline_clusters_to_online,
    cosine_similarity,
    l2_normalize,
    pcm_rms,
    slice_pcm,
    summarize_speakers,
)
from asr_hub.diarization.models import (
    DiarizationModelPaths,
    download_diarization_models,
    find_diarization_models,
    resolve_diarization_model_dir,
)
from asr_hub.diarization.pipeline import (
    OfflineDiarizationPipeline,
    OfflineDiarizationResult,
    merge_speaker_turns,
)
from asr_hub.diarization.session_store import SpeakerSessionStore, SpeakerState
from asr_hub.diarization.sherpa_engine import SherpaOnnxDiarizer, SherpaOnnxSpeakerEmbedder

__all__ = [
    "BaseDiarizer",
    "BaseSpeakerEmbedder",
    "DiarizationModelPaths",
    "DiarizationOptions",
    "DiarizedSegment",
    "OfflineDiarizationPipeline",
    "OfflineDiarizationResult",
    "OnlineSpeakerMatch",
    "SherpaOnnxDiarizer",
    "SherpaOnnxSpeakerEmbedder",
    "SpeakerSessionStore",
    "SpeakerState",
    "SpeakerTurn",
    "align_offline_clusters_to_online",
    "cosine_similarity",
    "download_diarization_models",
    "find_diarization_models",
    "l2_normalize",
    "merge_speaker_turns",
    "pcm_rms",
    "resolve_diarization_model_dir",
    "slice_pcm",
    "summarize_speakers",
]
