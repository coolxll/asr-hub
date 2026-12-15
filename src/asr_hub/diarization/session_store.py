"""Thread-safe online speaker session store for VAD-chunk speaker alignment."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from asr_hub.diarization.base import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    OnlineSpeakerMatch,
    SpeakerTurn,
    cosine_similarity,
    l2_normalize,
    pcm_rms,
    slice_pcm,
)

if TYPE_CHECKING:
    from asr_hub.config import DiarizationConfig


@dataclass
class SpeakerState:
    """Multi-prototype representation of a single speaker within a session track."""

    speaker_id: str
    centroid: list[float]
    prototypes: list[list[float]] = field(default_factory=list)
    count: int = 1
    speaker_name: str | None = None
    last_seen: float = 0.0

    def similarity(self, embedding: Sequence[float]) -> float:
        c_sim = cosine_similarity(embedding, self.centroid)
        if not self.prototypes:
            return c_sim
        p_sim = max(cosine_similarity(embedding, p) for p in self.prototypes)
        return 0.6 * c_sim + 0.4 * p_sim

    def update(
        self,
        embedding: Sequence[float],
        *,
        now: float,
        max_prototypes: int = 12,
    ) -> None:
        normed = l2_normalize(embedding)
        self.count += 1
        alpha = max(0.15, min(0.35, 1.0 / self.count))
        blended = [
            (1.0 - alpha) * c + alpha * e
            for c, e in zip(self.centroid, normed, strict=True)
        ]
        self.centroid = l2_normalize(blended)
        self.last_seen = now

        if not self.prototypes:
            self.prototypes.append(normed)
            return

        max_proto_sim = max(cosine_similarity(normed, p) for p in self.prototypes)
        if len(self.prototypes) < max_prototypes:
            if max_proto_sim < 0.96:
                self.prototypes.append(normed)
        elif max_proto_sim < 0.92:
            # Replace the oldest prototype to keep a diverse rolling pool
            self.prototypes.pop(0)
            self.prototypes.append(normed)


@dataclass
class _SessionTrackState:
    session_id: str
    track: str
    speakers: list[SpeakerState] = field(default_factory=list)
    last_speaker_id: str | None = None
    last_utterance_time: float = 0.0
    updated_at: float = 0.0


def _merge_micro_turns(
    turns: list[SpeakerTurn],
    *,
    merge_gap_s: float = 0.4,
    min_turn_s: float = 0.5,
) -> list[SpeakerTurn]:
    """Merge adjacent same-speaker micro-turns and filter short noise glitches."""
    if not turns:
        return []
    ordered = sorted(turns, key=lambda t: (t.start_s, t.end_s))
    merged: list[SpeakerTurn] = []
    for t in ordered:
        if t.duration_s <= 0:
            continue
        if (
            merged
            and merged[-1].speaker_id == t.speaker_id
            and (t.start_s - merged[-1].end_s) <= merge_gap_s
        ):
            merged[-1] = SpeakerTurn(
                start_s=merged[-1].start_s,
                end_s=max(merged[-1].end_s, t.end_s),
                speaker_id=merged[-1].speaker_id,
                confidence=merged[-1].confidence,
            )
        else:
            merged.append(
                SpeakerTurn(
                    start_s=t.start_s,
                    end_s=t.end_s,
                    speaker_id=t.speaker_id,
                    confidence=t.confidence,
                )
            )

    filtered = [t for t in merged if t.duration_s >= min_turn_s]
    return filtered or merged


class SpeakerSessionStore:
    """Thread-safe in-memory online speaker pool keyed by ``(session_id, track)``."""

    SHORT_INHERIT_WINDOW_SECONDS = 3.0
    MIN_RMS_ENERGY = 0.002

    def __init__(
        self,
        config: DiarizationConfig | None = None,
        *,
        max_sessions: int = 32,
        max_prototypes: int = 12,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if config is None:
            from asr_hub.config import DiarizationConfig

            config = DiarizationConfig()
        self.config = config
        self.max_sessions = max(1, int(max_sessions))
        self.max_prototypes = max(1, int(max_prototypes))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], _SessionTrackState] = {}

    def _evict_locked(self, now: float) -> int:
        ttl = max(1, int(self.config.online_session_ttl_seconds))
        expired = [k for k, st in self._sessions.items() if (now - st.updated_at) >= ttl]
        for k in expired:
            del self._sessions[k]
        # Enforce max_sessions cap by evicting least-recently-updated entries
        while len(self._sessions) > self.max_sessions:
            oldest_key = min(self._sessions, key=lambda k: self._sessions[k].updated_at)
            del self._sessions[oldest_key]
            expired.append(oldest_key)
        return len(expired)

    def evict_expired(self) -> int:
        with self._lock:
            return self._evict_locked(self._clock())

    def active_session_count(self) -> int:
        with self._lock:
            self._evict_locked(self._clock())
            return len(self._sessions)

    def delete_session(self, session_id: str) -> int:
        """Idempotently remove all track states belonging to ``session_id``."""
        with self._lock:
            keys = [k for k in self._sessions if k[0] == session_id]
            for k in keys:
                del self._sessions[k]
            return len(keys)

    def export_centroids(self, session_id: str, track: str = "default") -> dict[str, list[float]]:
        """Return ``{speaker_id: centroid}`` for offline-to-online label alignment."""
        with self._lock:
            self._evict_locked(self._clock())
            state = self._sessions.get((session_id, track))
            if state is None and track == "default":
                # Convenient fallback when session only has a single active track (e.g. "mic")
                matches = [st for (sid, _trk), st in self._sessions.items() if sid == session_id]
                if len(matches) == 1:
                    state = matches[0]
            if state is None:
                return {}
            return {spk.speaker_id: list(spk.centroid) for spk in state.speakers}

    def assign_embedding(
        self,
        session_id: str,
        track: str,
        embedding: Sequence[float] | None,
        *,
        duration_s: float,
        rms: float = 1.0,
        max_speakers: int | None = None,
    ) -> OnlineSpeakerMatch:
        """Apply 3-zone gating to assign a chunk embedding to a session speaker."""
        now = self._clock()
        cfg = self.config
        eff_max_speakers = max(
            1,
            int(max_speakers) if (max_speakers and max_speakers > 0) else int(cfg.online_max_speakers),
        )

        with self._lock:
            self._evict_locked(now)
            key = (session_id, track or "default")
            state = self._sessions.get(key)
            if state is None:
                state = _SessionTrackState(session_id=session_id, track=key[1], updated_at=now)
                self._sessions[key] = state
            state.updated_at = now

            is_short_or_quiet = (
                duration_s < float(cfg.online_min_embed_seconds)
                or rms < self.MIN_RMS_ENERGY
                or embedding is None
            )

            # Zone 0: Short utterance or low RMS energy -> NEVER update centroid or spawn new speaker
            if is_short_or_quiet:
                if (
                    state.last_speaker_id is not None
                    and (now - state.last_utterance_time) < self.SHORT_INHERIT_WINDOW_SECONDS
                ):
                    state.last_utterance_time = now
                    return OnlineSpeakerMatch(
                        speaker_id=state.last_speaker_id,
                        confidence="low",
                        score=0.0,
                        is_new=False,
                        updated_centroid=False,
                    )
                if embedding is not None and state.speakers:
                    normed = l2_normalize(embedding)
                    best_spk, best_score = max(
                        ((s, s.similarity(normed)) for s in state.speakers),
                        key=lambda item: item[1],
                    )
                    state.last_speaker_id = best_spk.speaker_id
                    state.last_utterance_time = now
                    return OnlineSpeakerMatch(
                        speaker_id=best_spk.speaker_id,
                        confidence="low",
                        score=round(best_score, 4),
                        speaker_name=best_spk.speaker_name,
                        is_new=False,
                        updated_centroid=False,
                    )
                fallback_id = state.last_speaker_id or (
                    state.speakers[0].speaker_id if state.speakers else "SPEAKER_01"
                )
                state.last_speaker_id = fallback_id
                state.last_utterance_time = now
                return OnlineSpeakerMatch(
                    speaker_id=fallback_id,
                    confidence="low",
                    score=0.0,
                    is_new=False,
                    updated_centroid=False,
                )

            assert embedding is not None
            normed = l2_normalize(embedding)

            # First valid speaker in this session track
            if not state.speakers:
                spk = SpeakerState(
                    speaker_id="SPEAKER_01",
                    centroid=normed,
                    prototypes=[normed],
                    count=1,
                    last_seen=now,
                )
                state.speakers.append(spk)
                state.last_speaker_id = spk.speaker_id
                state.last_utterance_time = now
                return OnlineSpeakerMatch(
                    speaker_id=spk.speaker_id,
                    confidence="high",
                    score=1.0,
                    is_new=True,
                    updated_centroid=True,
                )

            best_spk, best_score = max(
                ((s, s.similarity(normed)) for s in state.speakers),
                key=lambda item: item[1],
            )

            # Zone 1: High-confidence match -> assign & update centroid/prototypes
            if best_score >= float(cfg.online_update_threshold):
                best_spk.update(normed, now=now, max_prototypes=self.max_prototypes)
                state.last_speaker_id = best_spk.speaker_id
                state.last_utterance_time = now
                return OnlineSpeakerMatch(
                    speaker_id=best_spk.speaker_id,
                    confidence="high",
                    score=round(best_score, 4),
                    speaker_name=best_spk.speaker_name,
                    is_new=False,
                    updated_centroid=True,
                )

            # Zone 2: Medium-confidence match -> assign without updating centroid
            if best_score >= float(cfg.online_assign_threshold):
                best_spk.last_seen = now
                state.last_speaker_id = best_spk.speaker_id
                state.last_utterance_time = now
                return OnlineSpeakerMatch(
                    speaker_id=best_spk.speaker_id,
                    confidence="medium",
                    score=round(best_score, 4),
                    speaker_name=best_spk.speaker_name,
                    is_new=False,
                    updated_centroid=False,
                )

            # Zone 3: Below assign threshold -> spawn new speaker only if long enough and under cap
            if (
                duration_s >= float(cfg.online_min_new_speaker_seconds)
                and len(state.speakers) < eff_max_speakers
            ):
                new_id = f"SPEAKER_{len(state.speakers) + 1:02d}"
                spk = SpeakerState(
                    speaker_id=new_id,
                    centroid=normed,
                    prototypes=[normed],
                    count=1,
                    last_seen=now,
                )
                state.speakers.append(spk)
                state.last_speaker_id = new_id
                state.last_utterance_time = now
                return OnlineSpeakerMatch(
                    speaker_id=new_id,
                    confidence="high",
                    score=round(best_score, 4),
                    is_new=True,
                    updated_centroid=True,
                )

            # Otherwise fall back to closest existing speaker without updating centroid
            state.last_speaker_id = best_spk.speaker_id
            state.last_utterance_time = now
            return OnlineSpeakerMatch(
                speaker_id=best_spk.speaker_id,
                confidence="low",
                score=round(best_score, 4),
                speaker_name=best_spk.speaker_name,
                is_new=False,
                updated_centroid=False,
            )

    def identify_chunk(
        self,
        pcm_bytes: bytes,
        *,
        session_id: str | None,
        track: str = "default",
        sample_rate: int = 16000,
        embedder: BaseSpeakerEmbedder,
        diarizer: BaseDiarizer | None = None,
        max_speakers: int | None = None,
    ) -> list[SpeakerTurn]:
        """Identify speaker(s) in a single VAD chunk, with optional intra-chunk splitting."""
        bytes_per_sec = sample_rate * 2
        duration_s = len(pcm_bytes) / bytes_per_sec if bytes_per_sec else 0.0
        if duration_s <= 0.0:
            return []

        # Intra-chunk micro-segmentation for long chunks (>= 3.5s)
        if diarizer is not None and duration_s >= float(self.config.online_intra_chunk_split_seconds):
            try:
                raw_turns = diarizer.diarize(pcm_bytes, sample_rate=sample_rate)
            except Exception:
                raw_turns = []
            micro_turns = _merge_micro_turns(raw_turns, merge_gap_s=0.4, min_turn_s=0.5)
            distinct_local = {t.speaker_id for t in micro_turns}
            if len(micro_turns) >= 2 and len(distinct_local) >= 2:
                resolved: list[SpeakerTurn] = []
                for turn in micro_turns:
                    sub_pcm = slice_pcm(pcm_bytes, turn.start_s, turn.end_s, sample_rate=sample_rate)
                    sub_dur = turn.duration_s
                    sub_rms = pcm_rms(sub_pcm)
                    if session_id:
                        emb = (
                            embedder.extract_embedding(sub_pcm, sample_rate=sample_rate)
                            if (sub_pcm and sub_dur >= float(self.config.online_min_embed_seconds) and sub_rms >= self.MIN_RMS_ENERGY)
                            else None
                        )
                        match = self.assign_embedding(
                            session_id,
                            track,
                            emb,
                            duration_s=sub_dur,
                            rms=sub_rms,
                            max_speakers=max_speakers,
                        )
                        resolved.append(
                            SpeakerTurn(
                                start_s=turn.start_s,
                                end_s=turn.end_s,
                                speaker_id=match.speaker_id,
                                confidence=match.confidence,
                                speaker_name=match.speaker_name,
                            )
                        )
                    else:
                        resolved.append(turn)
                return resolved

        # Single-speaker fast path
        rms = pcm_rms(pcm_bytes)
        if session_id:
            emb = (
                embedder.extract_embedding(pcm_bytes, sample_rate=sample_rate)
                if (duration_s >= float(self.config.online_min_embed_seconds) and rms >= self.MIN_RMS_ENERGY)
                else None
            )
            match = self.assign_embedding(
                session_id,
                track,
                emb,
                duration_s=duration_s,
                rms=rms,
                max_speakers=max_speakers,
            )
            return [
                SpeakerTurn(
                    start_s=0.0,
                    end_s=round(duration_s, 3),
                    speaker_id=match.speaker_id,
                    confidence=match.confidence,
                    speaker_name=match.speaker_name,
                )
            ]

        return [
            SpeakerTurn(
                start_s=0.0,
                end_s=round(duration_s, 3),
                speaker_id="SPEAKER_01",
                confidence="high",
            )
        ]
