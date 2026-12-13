"""Unit tests for Phase 1 + Phase 2 speaker diarization, online alignment, and local_only enforcement."""

from __future__ import annotations

import importlib.util
import io
import json
import sqlite3
import struct
import time
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asr_hub.cli import build_parser
from asr_hub.config import AppConfig, ConfigManager, DiarizationConfig
from asr_hub.diarization import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    DiarizationOptions,
    SherpaOnnxDiarizer,
    SherpaOnnxSpeakerEmbedder,
    SpeakerSessionStore,
    SpeakerTurn,
    align_offline_clusters_to_online,
    find_diarization_models,
    merge_speaker_turns,
)
from asr_hub.history import HistoryStore
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.server import create_app


def _make_wav_bytes(duration_s: float = 2.0, amplitude: int = 4000, sample_rate: int = 16000) -> bytes:
    """Create a 16kHz 16-bit mono WAV with deterministic non-silent PCM samples."""
    n_samples = max(1, int(sample_rate * duration_s))
    sample = struct.pack("<h", amplitude)
    pcm = sample * n_samples
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _make_pcm(duration_s: float = 2.0, amplitude: int = 4000, sample_rate: int = 16000) -> bytes:
    n_samples = max(1, int(sample_rate * duration_s))
    return struct.pack("<h", amplitude) * n_samples


class _FakeProvider(BaseASRProvider):
    def __init__(self, name: str, text: str = "测试文本", kind: str = "cloud") -> None:
        self.name = name
        self.label = f"Fake {name}"
        self.description = f"Fake {kind} provider"
        self.kind = kind
        self._text = text
        self.calls: int = 0

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000, timeout: float = 45.0) -> ASRResult:
        self.calls += 1
        return ASRResult(text=f"{self._text}#{self.calls}", provider=self.name, latency_ms=5)


class _MockDiarizer(BaseDiarizer):
    name = "mock_diarizer"

    def __init__(self, turns: list[SpeakerTurn] | None = None, available: bool = True) -> None:
        self._turns = turns or []
        self._available = available

    def is_available(self) -> tuple[bool, str | None]:
        if not self._available:
            return False, "mock diarizer unavailable"
        return True, None

    def diarize(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        options: DiarizationOptions | None = None,
    ) -> list[SpeakerTurn]:
        return [
            SpeakerTurn(
                start_s=t.start_s,
                end_s=t.end_s,
                speaker_id=t.speaker_id,
                confidence=t.confidence,
                speaker_name=t.speaker_name,
                embedding=list(t.embedding) if t.embedding is not None else None,
            )
            for t in self._turns
        ]


class _MockEmbedder(BaseSpeakerEmbedder):
    name = "mock_embedder"

    def __init__(self, embeddings: list[list[float]] | None = None, available: bool = True) -> None:
        self._embeddings = list(embeddings or [[1.0, 0.0, 0.0, 0.0]])
        self._idx = 0
        self._available = available

    def is_available(self) -> tuple[bool, str | None]:
        if not self._available:
            return False, "mock embedder unavailable"
        return True, None

    def extract_embedding(self, pcm_bytes: bytes, sample_rate: int = 16000) -> list[float] | None:
        vec = self._embeddings[min(self._idx, len(self._embeddings) - 1)]
        self._idx += 1
        return list(vec)


# ── 1. Online SpeakerSessionStore: 3-zone gating, multi-prototype, TTL, track isolation ──


def test_online_session_store_three_zone_gating_and_no_short_drift() -> None:
    now = [100.0]
    cfg = DiarizationConfig(
        enabled=True,
        online_assign_threshold=0.58,
        online_update_threshold=0.72,
        online_min_embed_seconds=1.0,
        online_min_new_speaker_seconds=1.5,
        online_max_speakers=3,
        online_session_ttl_seconds=60,
    )
    store = SpeakerSessionStore(cfg, clock=lambda: now[0])

    # 1. First long utterance creates SPEAKER_01
    m1 = store.assign_embedding("s1", "mic", [1.0, 0.0, 0.0, 0.0], duration_s=2.0)
    assert m1.speaker_id == "SPEAKER_01"
    assert m1.is_new is True
    assert m1.confidence == "high"
    assert m1.updated_centroid is True
    c_before = store.export_centroids("s1", "mic")["SPEAKER_01"]

    # 2. Short utterance (<1.0s) within 3.0s inherits SPEAKER_01 and NEVER updates centroid
    now[0] += 1.5
    m_short = store.assign_embedding("s1", "mic", [0.0, 1.0, 0.0, 0.0], duration_s=0.6)
    assert m_short.speaker_id == "SPEAKER_01"
    assert m_short.confidence == "low"
    assert m_short.updated_centroid is False
    assert store.export_centroids("s1", "mic")["SPEAKER_01"] == c_before

    # 3. Medium-confidence match (0.58 <= cos < 0.72) assigns without updating centroid
    # cos([0.65, 0.76, 0, 0], [1, 0, 0, 0]) ~= 0.65
    now[0] += 2.0
    m_med = store.assign_embedding("s1", "mic", [0.65, 0.76, 0.0, 0.0], duration_s=2.0)
    assert m_med.speaker_id == "SPEAKER_01"
    assert m_med.confidence == "medium"
    assert m_med.updated_centroid is False
    assert store.export_centroids("s1", "mic")["SPEAKER_01"] == c_before

    # 4. High-confidence match (>= 0.72) assigns AND updates centroid
    now[0] += 2.0
    m_high = store.assign_embedding("s1", "mic", [0.95, 0.31, 0.0, 0.0], duration_s=2.0)
    assert m_high.speaker_id == "SPEAKER_01"
    assert m_high.confidence == "high"
    assert m_high.updated_centroid is True
    assert store.export_centroids("s1", "mic")["SPEAKER_01"] != c_before

    # 5. Low score with 1.0s <= dur < 1.5s does NOT spawn new speaker
    now[0] += 2.0
    m_short_diff = store.assign_embedding("s1", "mic", [0.0, 1.0, 0.0, 0.0], duration_s=1.2)
    assert m_short_diff.speaker_id == "SPEAKER_01"
    assert m_short_diff.is_new is False
    assert m_short_diff.confidence == "low"
    assert len(store.export_centroids("s1", "mic")) == 1

    # 6. Low score with dur >= 1.5s creates SPEAKER_02
    now[0] += 2.0
    m_new2 = store.assign_embedding("s1", "mic", [0.0, 1.0, 0.0, 0.0], duration_s=2.0)
    assert m_new2.speaker_id == "SPEAKER_02"
    assert m_new2.is_new is True
    assert m_new2.confidence == "high"

    # 7. Create SPEAKER_03, then 4th distinct speaker hits max_speakers=3 cap
    now[0] += 2.0
    m_new3 = store.assign_embedding("s1", "mic", [0.0, 0.0, 1.0, 0.0], duration_s=2.0)
    assert m_new3.speaker_id == "SPEAKER_03"
    assert m_new3.is_new is True

    now[0] += 2.0
    m_capped = store.assign_embedding("s1", "mic", [0.0, 0.0, 0.0, 1.0], duration_s=2.5)
    assert m_capped.is_new is False
    assert m_capped.confidence == "low"
    assert len(store.export_centroids("s1", "mic")) == 3

    # 8. Track isolation & session delete
    m_remote = store.assign_embedding("s1", "remote", [0.0, 0.0, 0.0, 1.0], duration_s=2.0)
    assert m_remote.speaker_id == "SPEAKER_01"
    assert store.active_session_count() == 2
    assert store.delete_session("s1") == 2
    assert store.delete_session("s1") == 0  # idempotent
    assert store.active_session_count() == 0

    # 9. TTL eviction
    store.assign_embedding("s2", "mic", [1.0, 0.0, 0.0, 0.0], duration_s=2.0)
    assert store.active_session_count() == 1
    now[0] += 61.0
    assert store.active_session_count() == 0


# ── 2. Offline turn merging & bipartite label alignment ──


def test_merge_speaker_turns_and_bipartite_alignment() -> None:
    turns = [
        SpeakerTurn(0.0, 0.15, "SPEAKER_01"),  # filtered (< min_duration_on=0.30)
        SpeakerTurn(0.5, 3.0, "SPEAKER_01"),
        SpeakerTurn(3.4, 6.0, "SPEAKER_01"),  # gap 0.4s <= 0.8s -> merges
        SpeakerTurn(6.1, 9.0, "SPEAKER_02"),
        SpeakerTurn(10.0, 40.0, "SPEAKER_02"),  # 30s > max_segment_seconds=25s -> split
    ]
    merged = merge_speaker_turns(turns, merge_gap_seconds=0.8, max_segment_seconds=25.0, min_duration_on=0.3)
    assert len(merged) == 4
    assert (merged[0].start_s, merged[0].end_s, merged[0].speaker_id) == (0.5, 6.0, "SPEAKER_01")
    assert (merged[1].start_s, merged[1].end_s, merged[1].speaker_id) == (6.1, 9.0, "SPEAKER_02")
    assert merged[2].duration_s == pytest.approx(25.0)
    assert merged[3].duration_s == pytest.approx(5.0)

    # Bipartite alignment: offline SPEAKER_01 matches online SPEAKER_02,
    # offline SPEAKER_02 matches online SPEAKER_01, offline SPEAKER_03 is new -> SPEAKER_03
    online = {
        "SPEAKER_01": [1.0, 0.0, 0.0],
        "SPEAKER_02": [0.0, 1.0, 0.0],
    }
    offline = {
        "SPEAKER_01": [0.05, 0.99, 0.0],
        "SPEAKER_02": [0.99, 0.05, 0.0],
        "SPEAKER_03": [0.0, 0.0, 1.0],
    }
    mapping = align_offline_clusters_to_online(offline, online, min_similarity=0.65)
    assert mapping == {
        "SPEAKER_01": "SPEAKER_02",
        "SPEAKER_02": "SPEAKER_01",
        "SPEAKER_03": "SPEAKER_03",
    }


# ── 3. Intra-chunk multi-speaker split on /v1/audio/transcriptions and /api/transcribe ──


def test_online_diarization_intra_chunk_split_and_unavailable_503(tmp_path: Path) -> None:
    cfg = AppConfig(
        enabled_providers=["local_p"],
        state_dir=str(tmp_path / "state"),
        diarization=DiarizationConfig(enabled=True, online_intra_chunk_split_seconds=3.5),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_FakeProvider("local_p", text="你好", kind="local"))

    # Mock diarizer detects 2 speakers inside a 5.0s chunk
    diar = _MockDiarizer(
        turns=[
            SpeakerTurn(0.0, 2.2, "SPEAKER_01"),
            SpeakerTurn(2.4, 4.9, "SPEAKER_02"),
        ]
    )
    emb = _MockEmbedder(
        embeddings=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    store = SpeakerSessionStore(cfg.diarization)
    app = create_app(
        config_manager=mgr,
        registry=reg,
        diarizer=diar,
        embedder=emb,
        session_store=store,
    )
    client = TestClient(app)

    # /health & /api/diarization/status
    h = client.get("/health").json()
    assert h["diarization_enabled"] is True
    assert h["diarization_available"] is True
    assert h["diarization_engine"] == "sherpa_onnx"
    assert h["diarization_online_supported"] is True
    assert h["voiceprint_profiles_count"] == 0

    wav = _make_wav_bytes(duration_s=5.0)
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("chunk.wav", wav, "audio/wav")},
        data={
            "model": "local_p",
            "response_format": "verbose_json",
            "diarize": "true",
            "session_id": "meet-1",
            "track": "mic",
            "local_only": "true",
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diarized"] is True
    assert body["speaker_id"] == "SPEAKER_01"
    assert len(body["segments"]) == 2
    assert body["segments"][0]["speaker_id"] == "SPEAKER_01"
    assert body["segments"][1]["speaker_id"] == "SPEAKER_02"
    for seg in body["segments"]:
        for key in (
            "id",
            "index",
            "start",
            "end",
            "start_s",
            "end_s",
            "start_ms",
            "end_ms",
            "text",
            "speaker_id",
            "speaker_name",
            "speaker_confidence",
            "provider",
            "seek",
            "tokens",
            "temperature",
            "avg_logprob",
            "compression_ratio",
            "no_speech_prob",
        ):
            assert key in seg

    # /api/diarization/status shows 1 active session, DELETE cleans it
    st = client.get("/api/diarization/status").json()
    assert st["active_sessions"] == 1
    d = client.delete("/api/diarization/sessions/meet-1").json()
    assert d == {"ok": True, "removed": 1}
    assert client.get("/api/diarization/status").json()["active_sessions"] == 0

    # /api/transcribe with diarize=true
    r2 = client.post(
        "/api/transcribe",
        files={"file": ("chunk.wav", wav, "audio/wav")},
        data={"provider": "local_p", "diarize": "true", "session_id": "meet-2", "track": "mic"},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["diarized"] is True
    assert len(b2["segments"]) == 2

    # Disabled diarization returns 503
    cfg_disabled = AppConfig(
        enabled_providers=["local_p"],
        state_dir=str(tmp_path / "state2"),
        diarization=DiarizationConfig(enabled=False),
    )
    mgr_d = ConfigManager(config=cfg_disabled, config_path=tmp_path / "config2.json")
    reg_d = ProviderRegistry(cfg_disabled)
    reg_d.register(_FakeProvider("local_p", text="ok", kind="local"))
    c_disabled = TestClient(create_app(config_manager=mgr_d, registry=reg_d, diarizer=diar, embedder=emb))
    r503 = c_disabled.post(
        "/v1/audio/transcriptions",
        files={"file": ("chunk.wav", wav, "audio/wav")},
        data={"response_format": "verbose_json", "diarize": "true"},
    )
    assert r503.status_code == 503


# ── 4. Offline /api/jobs diarization + online-to-offline alignment + SSE stages + cache isolation ──


def test_offline_job_diarization_alignment_sse_and_cache_isolation(tmp_path: Path) -> None:
    cfg = AppConfig(
        enabled_providers=["local_p"],
        state_dir=str(tmp_path / "state"),
        diarization=DiarizationConfig(enabled=True, merge_gap_seconds=0.8),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_FakeProvider("local_p", text="段落", kind="local"))

    # Pre-populate online session centroids: SPEAKER_01=[1,0,0], SPEAKER_02=[0,1,0]
    store = SpeakerSessionStore(cfg.diarization)
    store.assign_embedding("sess-align", "mic", [1.0, 0.0, 0.0], duration_s=2.0)
    store.assign_embedding("sess-align", "mic", [0.0, 1.0, 0.0], duration_s=2.0)

    # Offline diarizer swaps cluster IDs: offline SPEAKER_01 has vec [0,1,0] -> should align to SPEAKER_02!
    diar = _MockDiarizer(
        turns=[
            SpeakerTurn(0.0, 1.5, "SPEAKER_01", embedding=[0.0, 1.0, 0.0]),
            SpeakerTurn(1.8, 3.0, "SPEAKER_01", embedding=[0.0, 1.0, 0.0]),  # merges with above (gap 0.3s)
            SpeakerTurn(3.2, 5.0, "SPEAKER_02", embedding=[1.0, 0.0, 0.0]),
        ]
    )
    emb = _MockEmbedder()
    hist = HistoryStore(tmp_path / "history.db")
    app = create_app(
        config_manager=mgr,
        registry=reg,
        history_store=hist,
        diarizer=diar,
        embedder=emb,
        session_store=store,
    )
    with TestClient(app) as client:
        wav = _make_wav_bytes(duration_s=5.0)

        # Step A: Submit non-diarized job first
        r_plain = client.post(
            "/api/jobs",
            files={"file": ("meeting.wav", wav, "audio/wav")},
            data={"provider": "local_p", "diarize": "false"},
        )
        assert r_plain.status_code == 202
        plain_id = r_plain.json()["job_id"]
        with client.stream("GET", f"/api/jobs/{plain_id}/events") as sse_resp:
            assert sse_resp.status_code == 200
            assert "event: done" in "".join(sse_resp.iter_text())
        j = client.get(f"/api/jobs/{plain_id}").json()
        assert j["status"] == "done"
        assert j["diarize"] is False

        # Step B: Submit diarized job with the EXACT SAME audio -> MUST NOT hit non-diarized cache!
        r_diar = client.post(
            "/api/jobs",
            files={"file": ("meeting.wav", wav, "audio/wav")},
            data={
                "provider": "local_p",
                "diarize": "true",
                "session_id": "sess-align",
                "track": "mic",
                "local_only": "true",
            },
        )
        assert r_diar.status_code == 202
        assert r_diar.json()["cached"] is False
        diar_id = r_diar.json()["job_id"]
        assert diar_id != plain_id

        with client.stream("GET", f"/api/jobs/{diar_id}/events") as sse_resp:
            assert sse_resp.status_code == 200
            raw_sse = "".join(sse_resp.iter_text())
        assert "event: done" in raw_sse

        jd = client.get(f"/api/jobs/{diar_id}").json()
        assert jd["status"] == "done", jd
        assert jd["diarize"] is True
        assert jd["local_only"] is True
        assert len(jd["segments"]) == 2
        # Aligned: first merged turn became SPEAKER_02, second became SPEAKER_01
        assert jd["segments"][0]["speaker_id"] == "SPEAKER_02"
        assert jd["segments"][1]["speaker_id"] == "SPEAKER_01"
        for seg in jd["segments"]:
            for k in ("index", "start_s", "end_s", "start_ms", "end_ms", "speaker_id", "speaker_name", "text", "provider"):
                assert k in seg
        assert len(jd["speakers"]) == 2
        by_spk = {s["speaker_id"]: s for s in jd["speakers"]}
        assert by_spk["SPEAKER_02"]["segments_count"] == 1
        assert by_spk["SPEAKER_02"]["duration_s"] == pytest.approx(3.0)
        assert by_spk["SPEAKER_01"]["duration_s"] == pytest.approx(1.8)

        # Step C: Re-submitting same diarized + local_only=true hits cache
        r_cached = client.post(
            "/api/jobs",
            files={"file": ("meeting.wav", wav, "audio/wav")},
            data={"provider": "local_p", "diarize": "true", "local_only": "true"},
        )
        assert r_cached.status_code == 200
        assert r_cached.json()["cached"] is True
        assert r_cached.json()["job_id"] == diar_id

        # Step D: Same diarized with local_only=false does NOT collide with local_only=true cache
        r_non_local = client.post(
            "/api/jobs",
            files={"file": ("meeting.wav", wav, "audio/wav")},
            data={"provider": "local_p", "diarize": "true", "local_only": "false"},
        )
        assert r_non_local.status_code == 202
        assert r_non_local.json()["cached"] is False


@pytest.mark.asyncio
async def test_job_manager_sse_emits_diarizing_and_aligning_stages(tmp_path: Path) -> None:
    from asr_hub.jobs import JobManager
    from asr_hub.llm.refiner import LLMRefiner

    cfg = AppConfig(
        enabled_providers=["local_p"],
        state_dir=str(tmp_path / "state"),
        diarization=DiarizationConfig(enabled=True),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_FakeProvider("local_p", text="你好", kind="local"))
    hist = HistoryStore(tmp_path / "history.db")
    store = SpeakerSessionStore(cfg.diarization)
    store.assign_embedding("sse-sess", "mic", [1.0, 0.0], duration_s=2.0)

    diar = _MockDiarizer(turns=[SpeakerTurn(0.0, 2.0, "SPEAKER_01", embedding=[1.0, 0.0])])
    jm = JobManager(mgr, reg, LLMRefiner(cfg.llm), hist, diarizer=diar, embedder=_MockEmbedder(), session_store=store)

    wav = _make_wav_bytes(duration_s=2.0)
    res = jm.submit_job(
        raw_bytes=wav,
        filename="sse.wav",
        provider="local_p",
        diarize=True,
        session_id="sse-sess",
        track="mic",
    )
    q = jm.subscribe(res["job_id"])
    stages: list[str] = []
    while True:
        item = await q.get()
        if item is None:
            break
        if item["event"] == "progress" and "stage" in item["data"]:
            stages.append(item["data"]["stage"])
    assert "diarizing" in stages
    assert "aligning" in stages
    assert "asr" in stages


# ── 5. local_only privacy enforcement across all routes ──


def test_local_only_blocks_cloud_and_allows_local(tmp_path: Path) -> None:
    cfg = AppConfig(
        enabled_providers=["cloud_p"],
        state_dir=str(tmp_path / "state"),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    cloud = _FakeProvider("cloud_p", text="cloud text", kind="cloud")
    local = _FakeProvider("local_p", text="local text", kind="local")
    reg.register(cloud)
    reg.register(local)

    app = create_app(config_manager=mgr, registry=reg)
    client = TestClient(app)
    wav = _make_wav_bytes(duration_s=1.0)

    # Explicit cloud provider with local_only=true -> 400
    r1 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"model": "cloud_p", "local_only": "true"},
    )
    assert r1.status_code == 400
    assert "local_only=true" in r1.json()["detail"]
    assert cloud.calls == 0

    # Auto chain with only cloud enabled -> 503
    r2 = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"provider": "auto", "local_only": "true"},
    )
    assert r2.status_code == 503
    assert "local_only=true" in r2.json()["detail"]
    assert cloud.calls == 0

    # Compare mode including cloud -> 400
    r3 = client.post(
        "/api/transcribe",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"providers": "cloud_p,local_p", "local_only": "true"},
    )
    assert r3.status_code == 400
    assert cloud.calls == 0

    # Async /api/jobs with local_only=true and only cloud enabled -> status="failed"
    r4 = client.post(
        "/api/jobs",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"provider": "auto", "local_only": "true"},
    )
    assert r4.status_code == 202
    jid = r4.json()["job_id"]
    for _ in range(50):
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert j["status"] == "failed"
    assert "local_only=true" in j["error"]
    assert cloud.calls == 0

    # Explicit local provider with local_only=true succeeds!
    r5 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav, "audio/wav")},
        data={"model": "local_p", "local_only": "true"},
    )
    assert r5.status_code == 200
    assert "local text" in r5.json()["text"]
    assert local.calls == 1
    assert cloud.calls == 0


# ── 6. HistoryStore SQLite schema migration + Sherpa graceful degradation + CLI ──


def test_history_store_migrates_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            filename TEXT NOT NULL DEFAULT '',
            file_sha256 TEXT NOT NULL DEFAULT '',
            file_size INTEGER NOT NULL DEFAULT 0,
            duration_seconds REAL NOT NULL DEFAULT 0.0,
            provider TEXT NOT NULL DEFAULT '',
            mode TEXT NOT NULL DEFAULT 'single',
            status TEXT NOT NULL DEFAULT 'done',
            chunks_total INTEGER NOT NULL DEFAULT 0,
            chunks_done INTEGER NOT NULL DEFAULT 0,
            error TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL DEFAULT '',
            raw_text TEXT NOT NULL DEFAULT '',
            refined_text TEXT NOT NULL DEFAULT '',
            llm_mode TEXT NOT NULL DEFAULT 'none',
            llm_model TEXT NOT NULL DEFAULT '',
            segments_json TEXT NOT NULL DEFAULT '[]',
            results_json TEXT NOT NULL DEFAULT '[]'
        )
        """
    )
    conn.execute(
        "INSERT INTO jobs (id, created_at, updated_at, filename, file_sha256, status, text) "
        "VALUES ('legacy1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 'old.wav', 'sha_old', 'done', 'old text')"
    )
    conn.commit()
    conn.close()

    store = HistoryStore(db_path)
    try:
        old = store.get_job("legacy1")
        assert old is not None
        assert old["diarize"] is False
        assert old["local_only"] is False
        assert old["speakers"] == []
        # Non-diarized lookup finds it, diarized lookup does NOT
        assert store.find_latest_by_sha256("sha_old", diarize=False) is not None
        assert store.find_latest_by_sha256("sha_old", diarize=True) is None
    finally:
        store.close()


def test_sherpa_engine_graceful_unavailable_and_model_discovery_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in ("sherpa_onnx", "numpy"):
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    cfg = DiarizationConfig(enabled=True, model_dir=str(tmp_path / "models"))
    d = SherpaOnnxDiarizer(cfg)
    e = SherpaOnnxSpeakerEmbedder(cfg)
    ok_d, reason_d = d.is_available()
    ok_e, reason_e = e.is_available()
    assert ok_d is False and reason_d and "asr-hub[diarize]" in reason_d
    assert ok_e is False and reason_e and "asr-hub[diarize]" in reason_e

    # Model discovery finds ONNX files > 1KB
    seg = tmp_path / "models" / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    emb = tmp_path / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    seg.parent.mkdir(parents=True, exist_ok=True)
    seg.write_bytes(b"0" * 2048)
    emb.write_bytes(b"1" * 2048)
    paths = find_diarization_models(tmp_path / "models", cfg)
    assert paths.is_complete is True
    assert paths.segmentation_model == seg
    assert paths.embedding_model == emb

    # CLI subcommand parser
    parser = build_parser()
    ns = parser.parse_args(["download-diarization-models", "--model-dir", str(tmp_path), "--force"])
    assert ns.command == "download-diarization-models"
    assert ns.force is True
