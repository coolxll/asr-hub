"""Silence-aware PCM audio chunker for long-audio transcription (pure Python)."""

from __future__ import annotations

import array
import math
import sys
from dataclasses import dataclass

from asr_hub.audio import TARGET_SAMPLE_RATE, TARGET_SAMPLE_WIDTH


@dataclass(slots=True)
class AudioChunk:
    """A single PCM slice with its original timeline offsets."""

    index: int
    start_s: float
    end_s: float
    pcm_bytes: bytes

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


def _frame_rms(pcm_slice: bytes, frame_samples: int) -> list[float]:
    """Compute RMS energy for each fixed-size 16-bit little-endian mono frame."""
    samples = array.array("h")
    samples.frombytes(pcm_slice)
    if sys.byteorder != "little":
        samples.byteswap()

    n_frames = len(samples) // frame_samples
    energies: list[float] = []
    for i in range(n_frames):
        base = i * frame_samples
        acc = 0
        for s in samples[base : base + frame_samples]:
            acc += s * s
        energies.append(math.sqrt(acc / frame_samples))
    return energies


def split_pcm_on_silence(
    pcm_bytes: bytes,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    sample_width: int = TARGET_SAMPLE_WIDTH,
    threshold_seconds: float = 40.0,
    target_seconds: float = 30.0,
    min_seconds: float | None = None,
    max_seconds: float | None = None,
    hard_max_seconds: float = 45.0,
    frame_ms: int = 20,
    min_tail_seconds: float = 2.0,
) -> list[AudioChunk]:
    """Split 16-bit mono PCM into silence-aligned chunks when longer than threshold.

    If total duration <= ``threshold_seconds``, returns a single chunk covering
    the entire buffer with zero analysis overhead.
    """
    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM (sample_width=2) is supported, got {sample_width}")

    bytes_per_sec = sample_rate * sample_width
    total_bytes = len(pcm_bytes) - (len(pcm_bytes) % sample_width)
    if total_bytes <= 0:
        return [AudioChunk(index=0, start_s=0.0, end_s=0.0, pcm_bytes=b"")]

    total_duration = total_bytes / bytes_per_sec
    if total_duration <= threshold_seconds:
        return [
            AudioChunk(
                index=0,
                start_s=0.0,
                end_s=round(total_duration, 3),
                pcm_bytes=pcm_bytes[:total_bytes],
            )
        ]

    # Derive sane search bounds relative to target/threshold/hard_max
    eff_hard_max = max(hard_max_seconds, threshold_seconds, target_seconds)
    eff_max = max_seconds if max_seconds is not None else min(threshold_seconds, eff_hard_max)
    eff_max = min(eff_max, eff_hard_max)
    eff_target = min(max(target_seconds, 1.0), eff_max)
    eff_min = min_seconds if min_seconds is not None else max(1.0, min(eff_target * (2.0 / 3.0), eff_target))
    eff_min = min(eff_min, eff_target)

    frame_samples = max(1, int(sample_rate * frame_ms / 1000))
    frame_bytes = frame_samples * sample_width

    def align_frame(sec: float) -> int:
        raw = int(round(sec * bytes_per_sec))
        return max(frame_bytes, (raw // frame_bytes) * frame_bytes)

    min_bytes = align_frame(eff_min)
    target_bytes = align_frame(eff_target)
    max_bytes = align_frame(eff_max)
    hard_max_bytes = align_frame(eff_hard_max)
    min_tail_bytes = int(round(min_tail_seconds * bytes_per_sec))

    chunks: list[AudioChunk] = []
    cur = 0
    idx = 0

    while cur < total_bytes:
        remain = total_bytes - cur
        if remain <= max_bytes:
            chunks.append(
                AudioChunk(
                    index=idx,
                    start_s=round(cur / bytes_per_sec, 3),
                    end_s=round(total_bytes / bytes_per_sec, 3),
                    pcm_bytes=pcm_bytes[cur:total_bytes],
                )
            )
            break

        # If remaining fits within hard cap and splitting at max_bytes would leave a tiny tail,
        # keep it whole instead of creating a < min_tail_seconds fragment.
        if remain <= hard_max_bytes and (remain - max_bytes) < min_tail_bytes:
            chunks.append(
                AudioChunk(
                    index=idx,
                    start_s=round(cur / bytes_per_sec, 3),
                    end_s=round(total_bytes / bytes_per_sec, 3),
                    pcm_bytes=pcm_bytes[cur:total_bytes],
                )
            )
            break

        win_start = cur + min_bytes
        win_end = min(cur + max_bytes, total_bytes)
        # Align win_end to whole frames from win_start
        win_len = ((win_end - win_start) // frame_bytes) * frame_bytes

        if win_len <= 0:
            cut = min(cur + max_bytes, total_bytes)
        else:
            rms = _frame_rms(pcm_bytes[win_start : win_start + win_len], frame_samples)
            if not rms:
                cut = min(cur + target_bytes, total_bytes)
            else:
                target_frame = max(0, min(len(rms) - 1, (target_bytes - min_bytes) // frame_bytes))
                # Pick lowest-RMS 20ms frame; apply a tiny distance penalty from target
                # so flat silence prefers cutting near target_seconds.
                best_i = 0
                best_score = float("inf")
                n_rms = len(rms)
                for i, energy in enumerate(rms):
                    # Mild 3-frame smoothing to prefer true pauses over single-frame dips
                    lo = max(0, i - 1)
                    hi = min(n_rms, i + 2)
                    smooth = sum(rms[lo:hi]) / (hi - lo)
                    dist_penalty = abs(i - target_frame) * 1e-3
                    score = smooth + dist_penalty
                    if score < best_score:
                        best_score = score
                        best_i = i
                cut = win_start + (best_i + 1) * frame_bytes

        # If cut leaves a tiny trailing tail (< min_tail_seconds), merge it if within hard cap.
        tail = total_bytes - cut
        if 0 < tail < min_tail_bytes and (total_bytes - cur) <= hard_max_bytes:
            cut = total_bytes

        # Guarantee forward progress and sample_width alignment
        cut = min(total_bytes, max(cur + sample_width, cut - (cut % sample_width)))
        chunks.append(
            AudioChunk(
                index=idx,
                start_s=round(cur / bytes_per_sec, 3),
                end_s=round(cut / bytes_per_sec, 3),
                pcm_bytes=pcm_bytes[cur:cut],
            )
        )
        cur = cut
        idx += 1

    return chunks
