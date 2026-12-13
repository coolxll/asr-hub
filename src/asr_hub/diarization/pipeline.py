"""Offline global speaker diarization + ASR orchestration pipeline."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from asr_hub.diarization.base import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    DiarizationOptions,
    DiarizedSegment,
    SpeakerTurn,
    align_offline_clusters_to_online,
    l2_normalize,
    slice_pcm,
    summarize_speakers,
)
from asr_hub.glossary import apply_glossary_replacements, apply_glossary_to_segments
from asr_hub.providers.registry import _join_chunk_texts

if TYPE_CHECKING:
    from asr_hub.config import DiarizationConfig
    from asr_hub.diarization.session_store import SpeakerSessionStore
    from asr_hub.providers.registry import ProviderRegistry


@dataclass(slots=True)
class OfflineDiarizationResult:
    """Output of ``OfflineDiarizationPipeline.run``."""

    text: str
    provider: str
    segments: list[dict[str, Any]]
    speakers: list[dict[str, Any]]
    chunks_total: int
    label_mapping: dict[str, str] = field(default_factory=dict)


def merge_speaker_turns(
    turns: Sequence[SpeakerTurn],
    *,
    merge_gap_seconds: float = 0.80,
    max_segment_seconds: float = 25.0,
    min_duration_on: float = 0.30,
) -> list[SpeakerTurn]:
    """Merge adjacent same-speaker turns within ``merge_gap_seconds`` capped at ``max_segment_seconds``."""
    if not turns:
        return []
    ordered = sorted((t for t in turns if t.duration_s > 0), key=lambda t: (t.start_s, t.end_s))
    if not ordered:
        return []

    filtered = [t for t in ordered if t.duration_s >= min_duration_on]
    working = filtered if filtered else ordered

    merged: list[SpeakerTurn] = []
    for t in working:
        if (
            merged
            and merged[-1].speaker_id == t.speaker_id
            and (t.start_s - merged[-1].end_s) <= merge_gap_seconds
            and (max(merged[-1].end_s, t.end_s) - merged[-1].start_s) <= max_segment_seconds
        ):
            merged[-1] = SpeakerTurn(
                start_s=merged[-1].start_s,
                end_s=max(merged[-1].end_s, t.end_s),
                speaker_id=merged[-1].speaker_id,
                confidence=merged[-1].confidence,
                speaker_name=merged[-1].speaker_name or t.speaker_name,
                embedding=merged[-1].embedding or t.embedding,
            )
        else:
            merged.append(
                SpeakerTurn(
                    start_s=t.start_s,
                    end_s=t.end_s,
                    speaker_id=t.speaker_id,
                    confidence=t.confidence,
                    speaker_name=t.speaker_name,
                    embedding=t.embedding,
                )
            )

    # Split any oversized single turn to stay under max_segment_seconds
    final_turns: list[SpeakerTurn] = []
    max_seg = max(1.0, float(max_segment_seconds))
    for t in merged:
        if t.duration_s <= max_seg:
            final_turns.append(t)
            continue
        cur = t.start_s
        while cur < t.end_s - 1e-6:
            nxt = min(t.end_s, cur + max_seg)
            if nxt - cur > 1e-3:
                final_turns.append(
                    SpeakerTurn(
                        start_s=cur,
                        end_s=nxt,
                        speaker_id=t.speaker_id,
                        confidence=t.confidence,
                        speaker_name=t.speaker_name,
                        embedding=t.embedding,
                    )
                )
            cur = nxt
    return final_turns


def _compute_offline_centroids(
    turns: Sequence[SpeakerTurn],
    pcm_bytes: bytes,
    *,
    sample_rate: int,
    embedder: BaseSpeakerEmbedder | None,
) -> dict[str, list[float]]:
    """Compute one L2-normalized centroid per offline speaker cluster."""
    by_speaker: dict[str, list[SpeakerTurn]] = {}
    for t in turns:
        by_speaker.setdefault(t.speaker_id, []).append(t)

    centroids: dict[str, list[float]] = {}
    for spk_id, spk_turns in by_speaker.items():
        # Pick up to 3 longest turns for stable centroid estimation
        top_turns = sorted(spk_turns, key=lambda t: t.duration_s, reverse=True)[:3]
        vecs: list[list[float]] = []
        for t in top_turns:
            if t.embedding is not None:
                vecs.append(l2_normalize(t.embedding))
            elif embedder is not None:
                seg_pcm = slice_pcm(pcm_bytes, t.start_s, t.end_s, sample_rate=sample_rate)
                if seg_pcm:
                    emb = embedder.extract_embedding(seg_pcm, sample_rate=sample_rate)
                    if emb is not None:
                        vecs.append(l2_normalize(emb))
        if not vecs:
            continue
        dim = len(vecs[0])
        avg = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
        centroids[spk_id] = l2_normalize(avg)
    return centroids


class OfflineDiarizationPipeline:
    """Global speaker diarization -> turn merging -> label alignment -> ASR transcription."""

    def __init__(
        self,
        config: DiarizationConfig,
        diarizer: BaseDiarizer,
        embedder: BaseSpeakerEmbedder | None,
        registry: ProviderRegistry,
        session_store: SpeakerSessionStore | None = None,
    ) -> None:
        self.config = config
        self.diarizer = diarizer
        self.embedder = embedder
        self.registry = registry
        self.session_store = session_store

    async def run(
        self,
        pcm_bytes: bytes,
        *,
        sample_rate: int = 16000,
        provider_name: str = "auto",
        local_only: bool = False,
        session_id: str | None = None,
        track: str = "default",
        options: DiarizationOptions | None = None,
        on_stage: Callable[[str, int], None] | None = None,
        on_asr_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
    ) -> OfflineDiarizationResult:
        if on_stage is not None:
            on_stage("diarizing", 0)

        raw_turns = await asyncio.to_thread(
            self.diarizer.diarize,
            pcm_bytes,
            sample_rate,
            options,
        )
        merged_turns = merge_speaker_turns(
            raw_turns,
            merge_gap_seconds=self.config.merge_gap_seconds,
            max_segment_seconds=self.config.max_segment_seconds,
            min_duration_on=self.config.min_duration_on,
        )

        if on_stage is not None:
            on_stage("diarizing", 100)

        label_mapping: dict[str, str] = {}
        if session_id and self.session_store is not None and merged_turns:
            online_centroids = self.session_store.export_centroids(session_id, track=track)
            if online_centroids:
                if on_stage is not None:
                    on_stage("aligning", 0)
                emb_for_align = (
                    self.embedder
                    if (self.embedder is not None and self.embedder.is_available()[0])
                    else None
                )
                offline_centroids = await asyncio.to_thread(
                    _compute_offline_centroids,
                    merged_turns,
                    pcm_bytes,
                    sample_rate=sample_rate,
                    embedder=emb_for_align,
                )
                if offline_centroids:
                    label_mapping = align_offline_clusters_to_online(
                        offline_centroids,
                        online_centroids,
                        min_similarity=0.65,
                    )
                    for t in merged_turns:
                        if t.speaker_id in label_mapping:
                            t.speaker_id = label_mapping[t.speaker_id]
                if on_stage is not None:
                    on_stage("aligning", 100)

        duration_s = len(pcm_bytes) / (sample_rate * 2) if sample_rate else 0.0

        # Fallback if diarizer returned no speech turns
        if not merged_turns:
            res, _ = await self.registry.transcribe_single(
                pcm_bytes,
                provider_name=provider_name,
                sample_rate=sample_rate,
                local_only=local_only,
            )
            seg = DiarizedSegment(
                index=0,
                start_s=0.0,
                end_s=round(duration_s, 3),
                speaker_id="SPEAKER_01",
                text=res.text,
                provider=res.provider,
                speaker_confidence="low",
            ).to_dict()
            if on_asr_progress is not None:
                on_asr_progress(1, 1, seg)
            return OfflineDiarizationResult(
                text=res.text,
                provider=res.provider,
                segments=[seg],
                speakers=summarize_speakers([seg]),
                chunks_total=1,
                label_mapping=label_mapping,
            )

        # Determine safe concurrency (local providers run sequentially to avoid CPU/VRAM thrashing)
        base_concurrency = max(1, int(self.registry.config.chunk_concurrency))
        if local_only:
            concurrency = 1
        elif provider_name and provider_name != "auto":
            prov = self.registry.get(provider_name)
            concurrency = 1 if getattr(prov, "kind", "cloud") == "local" else base_concurrency
        else:
            chain = self.registry.enabled_chain(local_only=False)
            first_kind = (
                getattr(self.registry.get(chain[0]), "kind", "cloud") if chain else "cloud"
            )
            concurrency = 1 if first_kind == "local" else base_concurrency

        sem = asyncio.Semaphore(concurrency)
        total = len(merged_turns)
        done_count = 0

        async def transcribe_turn(idx: int, turn: SpeakerTurn) -> dict[str, Any]:
            nonlocal done_count
            async with sem:
                seg_pcm = slice_pcm(pcm_bytes, turn.start_s, turn.end_s, sample_rate=sample_rate)
                seg_text = ""
                seg_provider = provider_name
                if seg_pcm:
                    res, _ = await self.registry.transcribe_single(
                        seg_pcm,
                        provider_name=provider_name,
                        sample_rate=sample_rate,
                        local_only=local_only,
                    )
                    seg_text = res.text.strip()
                    seg_provider = res.provider
                seg = DiarizedSegment(
                    index=idx,
                    start_s=turn.start_s,
                    end_s=turn.end_s,
                    speaker_id=turn.speaker_id,
                    speaker_name=turn.speaker_name,
                    speaker_confidence=turn.confidence,
                    text=seg_text,
                    provider=seg_provider,
                ).to_dict()
                done_count += 1
                if on_asr_progress is not None:
                    on_asr_progress(done_count, total, seg)
                return seg

        segments = list(
            await asyncio.gather(*(transcribe_turn(i, t) for i, t in enumerate(merged_turns)))
        )
        segments.sort(key=lambda s: int(s["index"]))

        if self.registry.config.glossary:
            segments = apply_glossary_to_segments(segments, self.registry.config.glossary)
            combined_text = apply_glossary_replacements(
                _join_chunk_texts([str(s["text"]) for s in segments]),
                self.registry.config.glossary,
            )
        else:
            combined_text = _join_chunk_texts([str(s["text"]) for s in segments])

        provider_counts = Counter(str(s["provider"]) for s in segments if s.get("provider"))
        primary_provider = provider_counts.most_common(1)[0][0] if provider_counts else provider_name
        speakers = summarize_speakers(segments)

        return OfflineDiarizationResult(
            text=combined_text,
            provider=primary_provider,
            segments=segments,
            speakers=speakers,
            chunks_total=total,
            label_mapping=label_mapping,
        )
