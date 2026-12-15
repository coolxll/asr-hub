"""Core data structures, abstract interfaces, and matching helpers for speaker diarization."""

from __future__ import annotations

import array
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class SpeakerTurn:
    """A contiguous time interval attributed to a single speaker."""

    start_s: float
    end_s: float
    speaker_id: str
    confidence: str = "high"
    speaker_name: str | None = None
    embedding: list[float] | None = None

    @property
    def duration_s(self) -> float:
        return max(0.0, float(self.end_s) - float(self.start_s))


@dataclass(slots=True)
class DiarizationOptions:
    """Optional hints passed to an offline or local diarization engine."""

    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    threshold: float | None = None


@dataclass(slots=True)
class DiarizedSegment:
    """A transcribed audio segment with speaker attribution."""

    index: int
    start_s: float
    end_s: float
    speaker_id: str
    text: str
    provider: str
    speaker_name: str | None = None
    speaker_confidence: str = "high"

    def to_dict(self) -> dict[str, Any]:
        start_s = round(float(self.start_s), 3)
        end_s = round(float(self.end_s), 3)
        return {
            "id": int(self.index),
            "index": int(self.index),
            "start": start_s,
            "end": end_s,
            "start_s": start_s,
            "end_s": end_s,
            "start_ms": int(round(start_s * 1000)),
            "end_ms": int(round(end_s * 1000)),
            "speaker_id": self.speaker_id,
            "speaker_name": self.speaker_name,
            "speaker_confidence": self.speaker_confidence,
            "text": self.text,
            "provider": self.provider,
        }


@dataclass(slots=True)
class OnlineSpeakerMatch:
    """Result of matching an online VAD chunk embedding against a session pool."""

    speaker_id: str
    confidence: str
    score: float
    speaker_name: str | None = None
    is_new: bool = False
    updated_centroid: bool = False


class BaseDiarizer(ABC):
    """Abstract interface for speaker diarization engines."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, unavailable_reason)."""

    @abstractmethod
    def diarize(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        options: DiarizationOptions | None = None,
    ) -> list[SpeakerTurn]:
        """Segment and cluster speakers in 16-bit mono PCM audio."""


class BaseSpeakerEmbedder(ABC):
    """Abstract interface for speaker embedding extraction."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, unavailable_reason)."""

    @abstractmethod
    def extract_embedding(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> list[float] | None:
        """Extract an L2-normalized speaker embedding from 16-bit mono PCM audio."""


def l2_normalize(vec: Sequence[float]) -> list[float]:
    """Return L2-normalized copy of a vector (or zeros if norm is 0)."""
    values = [float(v) for v in vec]
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 1e-12:
        return [0.0 for _ in values]
    inv = 1.0 / norm
    return [v * inv for v in values]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors in pure Python."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b, strict=True):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / denom))


def pcm_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS energy in [0.0, 1.0] for 16-bit signed LE mono PCM."""
    n_bytes = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if n_bytes <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:n_bytes])
    if not samples:
        return 0.0
    mean_sq = sum(s * s for s in samples) / len(samples)
    return math.sqrt(mean_sq) / 32768.0


def slice_pcm(
    pcm_bytes: bytes,
    start_s: float,
    end_s: float,
    *,
    sample_rate: int = 16000,
    sample_width: int = 2,
) -> bytes:
    """Slice 16-bit mono PCM bytes by [start_s, end_s] aligned to sample boundaries."""
    if not pcm_bytes:
        return b""
    bytes_per_sec = sample_rate * sample_width
    total_bytes = len(pcm_bytes) - (len(pcm_bytes) % sample_width)
    start_idx = max(0, int(round(start_s * bytes_per_sec)))
    end_idx = min(total_bytes, int(round(end_s * bytes_per_sec)))
    start_idx -= start_idx % sample_width
    end_idx -= end_idx % sample_width
    if end_idx <= start_idx:
        return b""
    return pcm_bytes[start_idx:end_idx]


_SPEAKER_NUM_RE = re.compile(r"(\d+)$")


def _extract_speaker_number(speaker_id: str) -> int | None:
    m = _SPEAKER_NUM_RE.search(speaker_id.strip())
    return int(m.group(1)) if m else None


def _hungarian_max_weight(weights: list[list[float]]) -> list[tuple[int, int]]:
    """Exact maximum-weight bipartite matching (pure Python Kuhn-Munkres).

    Accepts a rectangular matrix ``weights`` of shape (n_rows, n_cols) and
    returns a list of ``(row_idx, col_idx)`` pairs maximizing total weight.
    """
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        mat = [[weights[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = [list(row) for row in weights]

    # Convert max-weight to min-cost with non-negative costs.
    max_val = max(max(row) for row in mat)
    cost = [[max_val - mat[i][j] for j in range(n_cols)] for i in range(n_rows)]

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            r_idx = p[j] - 1
            c_idx = j - 1
            if transposed:
                pairs.append((c_idx, r_idx))
            else:
                pairs.append((r_idx, c_idx))
    return pairs


def align_offline_clusters_to_online(
    offline_centroids: dict[str, Sequence[float]],
    online_centroids: dict[str, Sequence[float]],
    *,
    min_similarity: float = 0.65,
) -> dict[str, str]:
    """Align offline speaker cluster IDs to online session speaker IDs.

    Uses exact maximum-weight bipartite matching over cosine similarity,
    accepting only pairs with similarity >= ``min_similarity``. Unmatched
    offline clusters receive fresh sequential ``SPEAKER_XX`` labels that do
    not collide with any existing online speaker label.
    """
    offline_ids = list(offline_centroids.keys())
    online_ids = list(online_centroids.keys())
    if not offline_ids:
        return {}
    if not online_ids:
        return {oid: oid for oid in offline_ids}

    sim_matrix: list[list[float]] = []
    for off_id in offline_ids:
        off_vec = offline_centroids[off_id]
        row = [max(0.0, cosine_similarity(off_vec, online_centroids[on_id])) for on_id in online_ids]
        sim_matrix.append(row)

    matched_pairs = _hungarian_max_weight(sim_matrix)
    mapping: dict[str, str] = {}
    used_labels: set[str] = set()

    for r_idx, c_idx in matched_pairs:
        sim = sim_matrix[r_idx][c_idx]
        if sim >= min_similarity:
            off_id = offline_ids[r_idx]
            on_id = online_ids[c_idx]
            mapping[off_id] = on_id
            used_labels.add(on_id)

    # Reserve all online numbers so unmatched offline clusters get fresh IDs
    existing_nums = [
        n for label in (set(online_ids) | used_labels) if (n := _extract_speaker_number(label)) is not None
    ]
    next_num = (max(existing_nums) + 1) if existing_nums else 1

    for off_id in offline_ids:
        if off_id in mapping:
            continue
        while f"SPEAKER_{next_num:02d}" in used_labels or f"SPEAKER_{next_num:02d}" in online_ids:
            next_num += 1
        new_label = f"SPEAKER_{next_num:02d}"
        mapping[off_id] = new_label
        used_labels.add(new_label)
        next_num += 1

    return mapping


def summarize_speakers(segments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-speaker total speaking duration and segment counts."""
    order: list[str] = []
    stats: dict[str, dict[str, Any]] = {}
    for seg in segments:
        spk_id = seg.get("speaker_id")
        if not spk_id:
            continue
        spk_id = str(spk_id)
        if spk_id not in stats:
            order.append(spk_id)
            stats[spk_id] = {
                "speaker_id": spk_id,
                "speaker_name": seg.get("speaker_name"),
                "duration_s": 0.0,
                "segments_count": 0,
            }
        start_s = float(seg.get("start_s", seg.get("start", 0.0)) or 0.0)
        end_s = float(seg.get("end_s", seg.get("end", start_s)) or start_s)
        stats[spk_id]["duration_s"] += max(0.0, end_s - start_s)
        stats[spk_id]["segments_count"] += 1
        if not stats[spk_id]["speaker_name"] and seg.get("speaker_name"):
            stats[spk_id]["speaker_name"] = seg.get("speaker_name")

    result: list[dict[str, Any]] = []
    for spk_id in order:
        item = stats[spk_id]
        item["duration_s"] = round(float(item["duration_s"]), 3)
        result.append(item)
    return result
