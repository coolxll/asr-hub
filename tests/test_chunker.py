"""Unit tests for silence-aware PCM chunking, concurrent chunked transcription, and retry/fallback."""

from __future__ import annotations

import asyncio
import io
import math
import struct
import threading
import time
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_hub.audio import load_pcm_from_file
from asr_hub.chunker import split_pcm_on_silence
from asr_hub.config import AppConfig, ConfigManager
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.server import create_app


def _make_tone_pcm(duration_s: float, amplitude: int = 8000, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _make_silence_pcm(duration_s: float, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    return b"\x00\x00" * n


def _pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def test_short_audio_not_split() -> None:
    pcm = _make_tone_pcm(12.0)
    chunks = split_pcm_on_silence(pcm, threshold_seconds=40.0)
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].start_s == 0.0
    assert chunks[0].end_s == pytest.approx(12.0, abs=0.01)
    assert chunks[0].pcm_bytes == pcm


def test_silence_boundary_split() -> None:
    # 25s tone + 2s silence (25..27s) + 33s tone = 60s total
    pcm = _make_tone_pcm(25.0) + _make_silence_pcm(2.0) + _make_tone_pcm(33.0)
    chunks = split_pcm_on_silence(
        pcm,
        threshold_seconds=40.0,
        target_seconds=30.0,
        min_seconds=20.0,
        max_seconds=40.0,
        hard_max_seconds=45.0,
    )
    assert len(chunks) == 2
    # Split point should land inside the 25.0..27.0s silence gap
    assert 25.0 <= chunks[0].end_s <= 27.0
    assert chunks[1].start_s == chunks[0].end_s
    assert chunks[1].end_s == pytest.approx(60.0, abs=0.01)
    assert b"".join(c.pcm_bytes for c in chunks) == pcm


def test_short_trailing_tail_merged_within_hard_cap() -> None:
    # 41.2s audio: exceeds 40s threshold, but tail past 40s is only 1.2s (< 2s) and 41.2s <= 45s hard cap
    pcm = _make_tone_pcm(41.2)
    chunks = split_pcm_on_silence(
        pcm,
        threshold_seconds=40.0,
        target_seconds=30.0,
        min_seconds=20.0,
        max_seconds=40.0,
        hard_max_seconds=45.0,
        min_tail_seconds=2.0,
    )
    assert len(chunks) == 1
    assert chunks[0].pcm_bytes == pcm


def test_long_audio_full_coverage_and_hard_cap() -> None:
    pcm = _make_tone_pcm(100.0)
    chunks = split_pcm_on_silence(
        pcm,
        threshold_seconds=40.0,
        target_seconds=30.0,
        min_seconds=20.0,
        max_seconds=40.0,
        hard_max_seconds=45.0,
    )
    assert len(chunks) >= 3
    assert b"".join(c.pcm_bytes for c in chunks) == pcm
    for i, c in enumerate(chunks):
        assert c.index == i
        assert c.duration_s <= 45.01
        if i > 0:
            assert c.start_s == chunks[i - 1].end_s


def test_load_pcm_from_file_native_wav(tmp_path: Path) -> None:
    pcm = _make_tone_pcm(0.5)
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_pcm_to_wav(pcm))
    norm = load_pcm_from_file(wav_path)
    assert norm.pcm == pcm
    assert norm.duration_seconds == pytest.approx(0.5, abs=0.01)


class _TaggedChunkProvider(BaseASRProvider):
    """Fake provider that tracks concurrency, supports out-of-order completion, and per-call failures."""

    def __init__(
        self,
        name: str,
        *,
        kind: str = "cloud",
        fail_first_n_on_tag: dict[int, int] | None = None,
        always_fail_tags: set[int] | None = None,
        sleep_by_tag: dict[int, float] | None = None,
    ) -> None:
        self.name = name
        self.label = f"Tagged {name}"
        self.description = "Test chunk provider"
        self.kind = kind
        self._fail_first = dict(fail_first_n_on_tag or {})
        self._always_fail = set(always_fail_tags or set())
        self._sleep_by_tag = dict(sleep_by_tag or {})
        self._lock = threading.Lock()
        self._in_flight = 0
        self.max_in_flight = 0
        self._seen_counts: dict[int, int] = {}

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000, timeout: float = 45.0) -> ASRResult:
        # Read middle int16 sample as chunk tag (boundary samples may be silence from the split gap)
        mid = (len(pcm_bytes) // 4) * 2
        tag = struct.unpack("<h", pcm_bytes[mid : mid + 2])[0]
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
            count = self._seen_counts.get(tag, 0) + 1
            self._seen_counts[tag] = count
        try:
            delay = self._sleep_by_tag.get(tag, 0.02)
            if delay > 0:
                time.sleep(delay)
            if tag in self._always_fail:
                raise RuntimeError(f"{self.name} permanent fail on {tag}")
            if count <= self._fail_first.get(tag, 0):
                raise RuntimeError(f"{self.name} transient fail #{count} on {tag}")
            return ASRResult(text=f"段{tag}", provider=self.name, latency_ms=10)
        finally:
            with self._lock:
                self._in_flight -= 1


def _make_tagged_pcm(tags: list[int], chunk_s: float = 3.0, sample_rate: int = 16000) -> bytes:
    """Create PCM with distinct int16 amplitudes separated by 0.2s silence so chunker splits cleanly."""
    parts: list[bytes] = []
    for tag in tags:
        # Fill with constant sample == tag (first sample identifies chunk)
        n = int(round((chunk_s - 0.2) * sample_rate))
        parts.append(struct.pack("<h", tag) * n)
        parts.append(_make_silence_pcm(0.2, sample_rate=sample_rate))
    return b"".join(parts)


def test_concurrent_chunked_transcription_ordering_retry_and_progress(tmp_path: Path) -> None:
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        enabled_providers=["cloud_p"],
        chunk_threshold_seconds=4.0,
        chunk_target_seconds=3.0,
        chunk_max_seconds=4.5,
        chunk_concurrency=4,
        chunk_retries=2,
    )
    reg = ProviderRegistry(cfg)
    # Chunk 0 sleeps longer than chunk 1 & 2 so chunks finish out of order; chunk 1 fails once then succeeds
    prov = _TaggedChunkProvider(
        "cloud_p",
        kind="cloud",
        fail_first_n_on_tag={200: 1},
        sleep_by_tag={100: 0.08, 200: 0.01, 300: 0.02},
    )
    reg.register(prov)

    pcm = _make_tagged_pcm([100, 200, 300], chunk_s=3.0)
    progress_events: list[tuple[int, int, int]] = []

    res, attempts = asyncio.run(
        reg.transcribe_single(
            pcm,
            provider_name="cloud_p",
            on_progress=lambda done, total, seg: progress_events.append((done, total, int(seg["index"]))),
        )
    )

    assert attempts == []
    assert res.provider == "cloud_p"
    assert res.extra["chunks"] == 3
    assert len(res.extra["segments"]) == 3
    assert res.text == "段100段200段300"
    assert prov.max_in_flight >= 2
    assert len(progress_events) == 3
    assert [e[0] for e in progress_events] == [1, 2, 3]


def test_local_provider_caps_chunk_concurrency_to_one(tmp_path: Path) -> None:
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        enabled_providers=["local_p"],
        chunk_threshold_seconds=4.0,
        chunk_target_seconds=3.0,
        chunk_max_seconds=4.5,
        chunk_concurrency=4,
        chunk_retries=0,
    )
    reg = ProviderRegistry(cfg)
    local_prov = _TaggedChunkProvider("local_p", kind="local", sleep_by_tag={100: 0.03, 200: 0.03, 300: 0.03})
    reg.register(local_prov)

    pcm = _make_tagged_pcm([100, 200, 300], chunk_s=3.0)
    res, _ = asyncio.run(reg.transcribe_single(pcm, provider_name="local_p"))

    assert res.extra["chunks"] == 3
    assert local_prov.max_in_flight == 1
    assert res.text == "段100段200段300"


def test_auto_mode_per_chunk_fallback(tmp_path: Path) -> None:
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        enabled_providers=["primary_p", "backup_p"],
        chunk_threshold_seconds=4.0,
        chunk_target_seconds=3.0,
        chunk_max_seconds=4.5,
        chunk_concurrency=3,
        chunk_retries=0,
    )
    reg = ProviderRegistry(cfg)
    reg.register(_TaggedChunkProvider("primary_p", always_fail_tags={200}))
    reg.register(_TaggedChunkProvider("backup_p"))

    pcm = _make_tagged_pcm([100, 200, 300], chunk_s=3.0)
    res, attempts = asyncio.run(reg.transcribe_single(pcm, provider_name="auto"))

    assert res.extra["chunks"] == 3
    assert res.text == "段100段200段300"
    seg_providers = [s["provider"] for s in res.extra["segments"]]
    assert seg_providers == ["primary_p", "backup_p", "primary_p"]
    assert len(attempts) == 1
    assert attempts[0]["provider"] == "primary_p"


def test_server_endpoints_include_chunks_and_segments(tmp_path: Path) -> None:
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        enabled_providers=["cloud_p"],
        chunk_threshold_seconds=4.0,
        chunk_target_seconds=3.0,
        chunk_max_seconds=4.5,
        chunk_concurrency=2,
        chunk_retries=0,
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_TaggedChunkProvider("cloud_p"))
    client = TestClient(create_app(config_manager=mgr, registry=reg))

    wav = _pcm_to_wav(_make_tagged_pcm([100, 200, 300], chunk_s=3.0))

    r1 = client.post(
        "/api/transcribe",
        files={"file": ("long.wav", wav, "audio/wav")},
        data={"provider": "cloud_p"},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["chunks"] == 3
    assert len(body1["segments"]) == 3
    assert body1["text"] == "段100段200段300"

    r2 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("long.wav", wav, "audio/wav")},
        data={"model": "cloud_p", "response_format": "verbose_json"},
    )
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["chunks"] == 3
    assert len(body2["segments"]) == 3
    assert body2["text"] == "段100段200段300"
