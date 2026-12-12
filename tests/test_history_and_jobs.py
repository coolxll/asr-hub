"""Unit tests for Tier-1 upgrades: SQLite history, glossary, Map-Reduce LLM, exporter, async jobs & SSE."""

from __future__ import annotations

import io
import json
import time
import types
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asr_hub.cli import build_parser
from asr_hub.config import AppConfig, ConfigManager, LLMConfig, LocalWhisperConfig
from asr_hub.exporter import export_transcript
from asr_hub.glossary import (
    apply_glossary_replacements,
    build_whisper_initial_prompt,
    parse_glossary,
)
from asr_hub.history import HistoryStore
from asr_hub.llm.refiner import LLMRefiner, RefineResult, split_text_for_llm
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.local_whisper import LocalWhisperProvider
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.server import create_app


def _make_wav_bytes(duration_s: float = 0.2, sample_val: bytes = b"\x01\x00") -> bytes:
    buf = io.BytesIO()
    n_samples = int(16000 * duration_s)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(sample_val * n_samples)
    return buf.getvalue()


class _FakeProvider(BaseASRProvider):
    def __init__(self, name: str, text: str = "", delay: float = 0.0) -> None:
        self.name = name
        self.label = f"Fake {name}"
        self.description = "Fake provider"
        self._text = text
        self._delay = delay

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000, timeout: float = 45.0) -> ASRResult:
        if self._delay:
            time.sleep(self._delay)
        return ASRResult(text=self._text, provider=self.name, latency_ms=10)


class _RecordingRefiner(LLMRefiner):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self.calls: list[dict[str, Any]] = []

    def is_configured(self) -> bool:
        return True

    async def refine(
        self,
        text: str,
        mode: str = "polish",
        custom_prompt: str | None = None,
        glossary_terms: list[str] | None = None,
        on_progress: Any = None,
    ) -> RefineResult:
        self.calls.append(
            {
                "text": text,
                "mode": mode,
                "custom_prompt": custom_prompt,
                "glossary_terms": glossary_terms,
            }
        )
        if on_progress is not None:
            on_progress("map", 1, 1)
        return RefineResult(text=f"[{mode}] {text}", mode=mode, model="mock-llm", latency_ms=15)


# ── 1. SQLite History Store ────────────────────────────────────────────────


def test_history_store_crud_search_and_dedup(tmp_path: Path) -> None:
    store = HistoryStore(tmp_path / "history.db")
    try:
        j1 = store.create_job(
            filename="meeting_alpha.wav",
            file_sha256="aaa111",
            file_size=1024,
            duration_seconds=12.5,
            provider="doubao",
            mode="single",
            status="queued",
        )
        assert len(j1["id"]) == 32
        assert j1["status"] == "queued"

        # Queued job should not match dedup
        assert store.find_latest_by_sha256("aaa111") is None

        updated = store.update_job(
            j1["id"],
            status="done",
            raw_text="原始文本内容",
            text="润色后文本内容",
            refined_text="润色后文本内容",
            llm_mode="polish",
            llm_model="gpt-4o-mini",
            segments=[{"index": 0, "start_s": 0.0, "end_s": 12.5, "text": "原始文本内容"}],
        )
        assert updated is not None
        assert updated["status"] == "done"
        assert len(updated["segments"]) == 1

        # Dedup lookup
        found = store.find_latest_by_sha256("aaa111")
        assert found is not None and found["id"] == j1["id"]
        assert store.find_latest_by_sha256("aaa111", provider="doubao") is not None
        assert store.find_latest_by_sha256("aaa111", provider="wetype") is None

        # Second job & search
        j2 = store.create_job(
            filename="podcast_beta.mp3",
            file_sha256="bbb222",
            provider="wetype",
            status="done",
            text="QuickLab DevOps discussion",
            raw_text="QuickLab DevOps discussion",
        )
        all_jobs = store.list_jobs()
        assert len(all_jobs) == 2
        assert all_jobs[0]["id"] == j2["id"]  # newest first

        hits = store.list_jobs(q="QuickLab")
        assert len(hits) == 1 and hits[0]["id"] == j2["id"]

        # Delete
        assert store.delete_job(j1["id"]) is True
        assert store.delete_job(j1["id"]) is False
        assert store.get_job(j1["id"]) is None
    finally:
        store.close()


# ── 2. Glossary / Hotwords & LocalWhisper prompt injection ─────────────────


def test_glossary_parsing_replacement_and_whisper_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [
        "# comment line",
        "快拉布=>QuickLab",
        "字节条动 -> 字节跳动",
        "DevOps",
        "Kubernetes",
    ]
    parsed = parse_glossary(entries)
    assert ("快拉布", "QuickLab") in parsed.replacements
    assert ("字节条动", "字节跳动") in parsed.replacements
    assert parsed.terms == ["DevOps", "Kubernetes"]
    assert "QuickLab" in parsed.prompt_terms
    assert "字节跳动" in parsed.prompt_terms

    replaced = apply_glossary_replacements("今天在快拉布讨论字节条动的DevOps实践", entries)
    assert replaced == "今天在QuickLab讨论字节跳动的DevOps实践"

    whisper_prompt = build_whisper_initial_prompt(entries)
    assert whisper_prompt is not None
    assert "DevOps" in whisper_prompt and "QuickLab" in whisper_prompt

    # Verify LocalWhisperProvider passes initial_prompt to model.transcribe
    captured_kwargs: dict[str, Any] = {}

    class _FakeModel:
        def transcribe(self, audio_np: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            captured_kwargs.update(kwargs)
            seg = types.SimpleNamespace(text="hello QuickLab")
            info = types.SimpleNamespace(language="zh")
            return [seg], info

    # Stub numpy if not installed in minimal test env
    fake_np = types.SimpleNamespace(
        int16="int16",
        float32="float32",
        frombuffer=lambda b, dtype=None: types.SimpleNamespace(astype=lambda _t: 0.0),
    )
    monkeypatch.setitem(__import__("sys").modules, "numpy", fake_np)

    prov = LocalWhisperProvider(LocalWhisperConfig(enabled=True), glossary_prompt=whisper_prompt)
    monkeypatch.setattr(prov, "is_available", lambda: (True, None))
    monkeypatch.setattr(prov, "_get_model", lambda: _FakeModel())

    res = prov.transcribe(b"\x00\x00" * 1600)
    assert res.text == "hello QuickLab"
    assert "initial_prompt" in captured_kwargs
    assert "DevOps" in captured_kwargs["initial_prompt"]

    # Explicit initial_prompt overrides glossary_prompt
    prov.transcribe(b"\x00\x00" * 1600, initial_prompt="CustomPrompt")
    assert captured_kwargs["initial_prompt"] == "CustomPrompt"


# ── 3. Long-Text Map-Reduce LLM Refiner ────────────────────────────────────


@pytest.mark.asyncio
async def test_llm_refiner_single_pass_with_glossary(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = LLMConfig(enabled=True, base_url="http://mock.local/v1", api_key="k", model="m1", max_single_pass_chars=500)
    refiner = LLMRefiner(cfg)
    recorded: list[tuple[str, str]] = []

    async def fake_chat(client: Any, system_prompt: str, user_content: str) -> str:
        recorded.append((system_prompt, user_content))
        return "润色结果"

    monkeypatch.setattr(refiner, "_chat_completion", fake_chat)

    res = await refiner.refine("这是一段短文本", mode="polish", glossary_terms=["QuickLab", "字节跳动"])
    assert res.text == "润色结果"
    assert len(recorded) == 1
    assert "参考专有名词/术语表（遇到同音/谐音错字请优先按此表修正）：QuickLab、字节跳动" in recorded[0][0]


@pytest.mark.asyncio
async def test_llm_refiner_map_reduce_polish_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    # Build long text with clean paragraph boundaries (~900 chars)
    long_text = "\n\n".join(f"第{i}段：" + ("这是一段很长的测试会议记录内容。" * 5) for i in range(12))
    blocks = split_text_for_llm(long_text, chunk_chars=250)
    assert len(blocks) >= 3
    assert all(len(b) <= 250 for b in blocks)

    cfg = LLMConfig(
        enabled=True,
        base_url="http://mock.local/v1",
        api_key="k",
        model="m-mr",
        max_single_pass_chars=300,
        chunk_chars=250,
    )
    refiner = LLMRefiner(cfg)

    # Test polish mode (Map only, concatenated in order)
    polish_calls: list[tuple[str, str]] = []
    polish_progress: list[tuple[str, int, int]] = []

    async def fake_polish(client: Any, system_prompt: str, user_content: str) -> str:
        polish_calls.append((system_prompt, user_content))
        return f"POLISHED<{user_content[:6]}>"

    monkeypatch.setattr(refiner, "_chat_completion", fake_polish)
    res_p = await refiner.refine(
        long_text,
        mode="polish",
        glossary_terms=["QuickLab"],
        on_progress=lambda stage, done, total: polish_progress.append((stage, done, total)),
    )
    assert len(polish_calls) == len(blocks)
    assert res_p.text.startswith("POLISHED<第0段：")
    assert all(stage == "map" for stage, _, _ in polish_progress)
    assert polish_progress[-1] == ("map", len(blocks), len(blocks))

    # Test summary mode (Map + Reduce)
    summary_calls: list[tuple[str, str]] = []
    summary_progress: list[tuple[str, int, int]] = []

    async def fake_summary(client: Any, system_prompt: str, user_content: str) -> str:
        summary_calls.append((system_prompt, user_content))
        if "第 1/" in user_content and "### 第 1/" in user_content:
            return "## 最终汇总\n- 要点一\n- 要点二"
        return f"MAP_NOTE<{user_content[:6]}>"

    monkeypatch.setattr(refiner, "_chat_completion", fake_summary)
    res_s = await refiner.refine(
        long_text,
        mode="summary",
        glossary_terms=["DevOps"],
        on_progress=lambda stage, done, total: summary_progress.append((stage, done, total)),
    )
    assert len(summary_calls) == len(blocks) + 1  # N map + 1 reduce
    assert "最终汇总" in res_s.text
    assert ("reduce", 1, 1) in summary_progress
    assert "DevOps" in summary_calls[-1][0]


# ── 4. Multi-Format Exporter & CLI ─────────────────────────────────────────


def test_exporter_formats_and_cli_arg() -> None:
    record = {
        "filename": "demo.mp3",
        "created_at": "2026-12-07T10:00:00+00:00",
        "duration_seconds": 65.5,
        "provider": "doubao",
        "mode": "single",
        "raw_text": "第一句。第二句。",
        "refined_text": "- 核心要点一",
        "text": "- 核心要点一",
        "llm_mode": "summary",
        "llm_model": "gpt-4o-mini",
        "segments": [
            {"index": 0, "start_s": 0.0, "end_s": 30.25, "text": "第一句。"},
            {"index": 1, "start_s": 30.25, "end_s": 65.5, "text": "第二句。"},
        ],
    }

    txt = export_transcript(record, "txt")
    assert txt == "- 核心要点一"

    md = export_transcript(record, "md")
    assert "# demo.mp3" in md
    assert "## LLM 整理结果" in md
    assert "- `[00:00]` 第一句。" in md
    assert "- `[00:30]` 第二句。" in md

    srt = export_transcript(record, "srt")
    assert "1\n00:00:00,000 --> 00:00:30,250\n第一句。" in srt
    assert "2\n00:00:30,250 --> 00:01:05,500\n第二句。" in srt

    vtt = export_transcript(record, "vtt")
    assert vtt.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:30.250\n第一句。" in vtt

    # Fallback single block when no segments
    fallback_srt = export_transcript({"raw_text": "短音频", "duration_seconds": 3.5}, "srt")
    assert "1\n00:00:00,000 --> 00:00:03,500\n短音频" in fallback_srt

    # CLI parser accepts --format
    parser = build_parser()
    parsed = parser.parse_args(["transcribe", "a.wav", "--format", "srt"])
    assert parsed.format == "srt"


# ── 5. Async Jobs, SSE, Dedup, History, Refine & Export APIs ───────────────


def _build_client(tmp_path: Path) -> tuple[TestClient, _RecordingRefiner]:
    cfg = AppConfig(
        enable_ui=True,
        enabled_providers=["ok_p", "second_p"],
        state_dir=str(tmp_path / "state"),
        db_path=str(tmp_path / "history.db"),
        glossary=["快拉布=>QuickLab", "DevOps"],
        llm=LLMConfig(enabled=True, api_key="sk-secret9999", model="mock-llm"),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_FakeProvider("ok_p", text="欢迎来到快拉布 DevOps"))
    reg.register(_FakeProvider("second_p", text="第二个引擎结果"))
    refiner = _RecordingRefiner(cfg.llm)
    app = create_app(config_manager=mgr, registry=reg, refiner=refiner)
    return TestClient(app), refiner


def test_async_jobs_sse_dedup_history_refine_and_export(tmp_path: Path) -> None:
    client, refiner = _build_client(tmp_path)
    wav = _make_wav_bytes()

    # 1) Submit async job
    r = client.post(
        "/api/jobs",
        files={"file": ("demo.wav", wav, "audio/wav")},
        data={"provider": "ok_p", "llm_mode": "none"},
    )
    assert r.status_code == 202
    body = r.json()
    assert body["cached"] is False
    job_id = body["job_id"]

    # 2) Consume SSE stream until done
    with client.stream("GET", f"/api/jobs/{job_id}/events") as sse_resp:
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        raw_sse = "".join(sse_resp.iter_text())
    assert "event: done" in raw_sse

    # 3) Verify job record & glossary replacement applied
    job_resp = client.get(f"/api/jobs/{job_id}")
    assert job_resp.status_code == 200
    job = job_resp.json()
    assert job["status"] == "done"
    assert job["raw_text"] == "欢迎来到QuickLab DevOps"
    assert job["text"] == "欢迎来到QuickLab DevOps"

    # 4) Replay SSE on already-finished job emits done immediately
    with client.stream("GET", f"/api/jobs/{job_id}/events") as replay:
        replay_text = "".join(replay.iter_text())
    assert "event: done" in replay_text

    # 5) Duplicate upload returns cached=True without re-running
    r_dup = client.post(
        "/api/jobs",
        files={"file": ("demo.wav", wav, "audio/wav")},
        data={"provider": "ok_p"},
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["cached"] is True
    assert r_dup.json()["job_id"] == job_id

    # 6) Duplicate upload with force=true creates a fresh job
    r_force = client.post(
        "/api/jobs",
        files={"file": ("demo.wav", wav, "audio/wav")},
        data={"provider": "ok_p", "force": "true"},
    )
    assert r_force.status_code == 202
    assert r_force.json()["cached"] is False
    force_id = r_force.json()["job_id"]
    assert force_id != job_id
    with client.stream("GET", f"/api/jobs/{force_id}/events") as s2:
        _ = "".join(s2.iter_text())

    # 7) Re-run LLM refine on existing history item without re-uploading audio
    r_ref = client.post(
        f"/api/history/{job_id}/refine",
        json={"llm_mode": "summary"},
    )
    assert r_ref.status_code == 200
    refined_job = r_ref.json()
    assert refined_job["llm_mode"] == "summary"
    assert refined_job["refined_text"] == "[summary] 欢迎来到QuickLab DevOps"
    assert refined_job["text"] == "[summary] 欢迎来到QuickLab DevOps"
    assert refiner.calls[-1]["glossary_terms"] == ["DevOps", "QuickLab"]

    # 8) Export in all 4 formats
    for fmt, expected_substr in (
        ("txt", "[summary] 欢迎来到QuickLab DevOps"),
        ("md", "# demo.wav"),
        ("srt", "00:00:00,000 -->"),
        ("vtt", "WEBVTT"),
    ):
        exp = client.get(f"/api/history/{job_id}/export", params={"format": fmt})
        assert exp.status_code == 200
        assert "attachment;" in exp.headers["content-disposition"]
        assert expected_substr in exp.text

    # 9) Synchronous /api/transcribe also persists into history
    r_sync = client.post(
        "/api/transcribe",
        files={"file": ("sync_call.wav", _make_wav_bytes(0.25, b"\x02\x00"), "audio/wav")},
        data={"provider": "second_p"},
    )
    assert r_sync.status_code == 200
    assert "job_id" in r_sync.json()

    # 10) History list, search & delete
    hist = client.get("/api/history").json()
    assert hist["count"] == 3
    search_hits = client.get("/api/history", params={"q": "sync_call"}).json()
    assert search_hits["count"] == 1

    del_resp = client.delete(f"/api/history/{force_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/api/history/{force_id}").status_code == 404

    # 11) Glossary exposed and editable via /api/config
    cfg_get = client.get("/api/config").json()
    assert "快拉布=>QuickLab" in cfg_get["glossary"]
    cfg_put = client.put("/api/config", json={"glossary": ["A=>B", "TermX"]})
    assert cfg_put.status_code == 200
    assert cfg_put.json()["glossary"] == ["A=>B", "TermX"]
