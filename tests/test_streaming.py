"""Tests for full-duplex streaming ASR providers and WS /ws/transcribe."""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from asr_hub.config import AppConfig, ConfigManager, LLMConfig
from asr_hub.llm.refiner import LLMRefiner, RefineResult
from asr_hub.providers import _common as common
from asr_hub.providers.baidu import BaiduProvider
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.doubao import DoubaoProvider
from asr_hub.providers.ifly import IFlyProvider
from asr_hub.providers.qwen import QwenProvider
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.providers.wetype import WeTypeProvider
from asr_hub.server import create_app


class _FakeBatchOnlyProvider(BaseASRProvider):
    supports_streaming = False

    def __init__(self, name: str, text: str = "batch fallback text", fail: bool = False) -> None:
        self.name = name
        self.label = f"Batch {name}"
        self.description = "Batch-only fake provider"
        self._text = text
        self._fail = fail
        self.transcribe_calls = 0

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        self.transcribe_calls += 1
        if self._fail:
            raise RuntimeError(f"{self.name} batch boom")
        return ASRResult(text=self._text, provider=self.name, latency_ms=15)


class _FakeStreamingProvider(BaseASRProvider):
    supports_streaming = True

    def __init__(
        self,
        name: str,
        partials: list[str] | None = None,
        final_text: str = "你好世界",
        fail_stream: bool = False,
        fail_batch: bool = False,
        batch_text: str | None = None,
    ) -> None:
        self.name = name
        self.label = f"Stream {name}"
        self.description = "Streaming fake provider"
        self._partials = partials if partials is not None else ["你好", "你好", "你好世界"]
        self._final_text = final_text
        self._fail_stream = fail_stream
        self._fail_batch = fail_batch
        self._batch_text = batch_text if batch_text is not None else final_text
        self.cancelled_observed = threading.Event()
        self.received_bytes = bytearray()

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        if self._fail_batch:
            raise RuntimeError(f"{self.name} batch boom")
        return ASRResult(text=self._batch_text, provider=self.name, latency_ms=22)

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        cancel = cancel_event or threading.Event()
        idx = 0
        finish_t0: float | None = None
        while not cancel.is_set():
            try:
                chunk = audio_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if chunk is None:
                finish_t0 = time.monotonic()
                break
            self.received_bytes.extend(chunk)
            if idx < len(self._partials):
                on_partial(self._partials[idx])
                idx += 1

        if cancel.is_set():
            self.cancelled_observed.set()
            return ASRResult(text="", provider=self.name, latency_ms=0)

        while idx < len(self._partials):
            on_partial(self._partials[idx])
            idx += 1

        if self._fail_stream:
            raise RuntimeError(f"{self.name} stream failed")

        latency_ms = int((time.monotonic() - (finish_t0 or time.monotonic())) * 1000)
        return ASRResult(text=self._final_text, provider=self.name, latency_ms=latency_ms)


class _FakeRefiner(LLMRefiner):
    def __init__(self, cfg: LLMConfig, fail: bool = False) -> None:
        super().__init__(cfg)
        self._fail = fail

    def is_configured(self) -> bool:
        return True

    async def refine(
        self,
        text: str,
        mode: str = "polish",
        custom_prompt: str | None = None,
        glossary_terms: list[str] | None = None,
    ) -> RefineResult:
        if self._fail:
            raise RuntimeError("LLM backend unavailable")
        if mode == "none":
            return RefineResult(text=text, mode="none", model="fake-llm", latency_ms=0)
        return RefineResult(text=f"[{mode}] {text}", mode=mode, model="fake-llm", latency_ms=18)


def _build_streaming_client(
    tmp_path: Path,
    *,
    enabled_providers: list[str],
    extra_providers: list[BaseASRProvider] | None = None,
    glossary: list[str] | None = None,
    enable_asr: bool = True,
    max_upload_mb: int = 200,
    refiner_fail: bool = False,
    custom_refiner: LLMRefiner | None = None,
) -> tuple[TestClient, Any]:
    cfg = AppConfig(
        enable_asr=enable_asr,
        enabled_providers=enabled_providers,
        glossary=glossary or [],
        max_upload_mb=max_upload_mb,
        state_dir=str(tmp_path / "state"),
        llm=LLMConfig(enabled=True, api_key="sk-testsecret1234", model="fake-llm"),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    for prov in extra_providers or []:
        reg.register(prov)
    app = create_app(
        config_manager=mgr,
        registry=reg,
        refiner=custom_refiner or _FakeRefiner(cfg.llm, fail=refiner_fail),
    )
    return TestClient(app), app


def test_cloud_providers_declare_supports_streaming(tmp_path: Path) -> None:
    store = common.StateStore(tmp_path / "state")
    cloud_providers: list[BaseASRProvider] = [
        QwenProvider(store),
        DoubaoProvider(store),
        WeTypeProvider(store),
        IFlyProvider(),
        BaiduProvider(store),
    ]
    for p in cloud_providers:
        assert p.supports_streaming is True, f"{p.name} should declare supports_streaming=True"

    batch_only = _FakeBatchOnlyProvider("batch_only")
    assert batch_only.supports_streaming is False
    with pytest.raises(NotImplementedError):
        batch_only.stream_transcribe(queue.Queue(), lambda _: None)


def test_health_and_providers_expose_streaming_metadata(tmp_path: Path) -> None:
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["qwen", "local_sensevoice"],
    )
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["streaming_ws"] is True

    p = client.get("/api/providers")
    assert p.status_code == 200
    by_name = {item["name"]: item for item in p.json()["providers"]}
    for name in ("qwen", "doubao", "wetype", "ifly", "baidu"):
        assert by_name[name]["supports_streaming"] is True
    for name in ("local_whisper", "local_sensevoice", "local_funasr", "openai_compat"):
        assert by_name[name]["supports_streaming"] is False

    disabled_client, _ = _build_streaming_client(
        tmp_path / "disabled_health",
        enabled_providers=["qwen"],
        enable_asr=False,
    )
    h_dis = disabled_client.get("/health")
    assert h_dis.status_code == 200
    assert h_dis.json()["streaming_ws"] is False


def test_ws_streaming_partials_dedup_final_and_history(tmp_path: Path) -> None:
    stream_p = _FakeStreamingProvider(
        "stream_ok",
        partials=["你好", "你好", "你好shijie", "你好shijie"],
        final_text="你好shijie",
    )
    client, app = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok"],
        extra_providers=[stream_p],
        glossary=["shijie=>世界"],
    )

    with client.websocket_connect("/ws/transcribe?provider=stream_ok&sample_rate=16000") as ws:
        ready = ws.receive_json()
        assert ready == {"type": "ready", "provider": "stream_ok", "sample_rate": 16000}

        # Send 3 chunks (0.3s total @ 16kHz 16-bit mono = 9600 bytes)
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_bytes(b"\x02\x00" * 1600)
        ws.send_bytes(b"\x03\x00" * 1600)
        ws.send_json({"type": "finish"})

        events: list[dict[str, Any]] = []
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] == "final":
                break

    partials = [e for e in events if e["type"] == "partial"]
    assert [p["text"] for p in partials] == ["你好", "你好世界"]
    assert all(p["provider"] == "stream_ok" for p in partials)

    final = events[-1]
    assert final["type"] == "final"
    assert final["provider"] == "stream_ok"
    assert final["text"] == "你好世界"
    assert final["raw_text"] == "你好世界"
    assert final["refined_text"] is None
    assert final["llm"] is None
    assert final["duration_seconds"] == pytest.approx(0.3, abs=0.01)
    assert final["job_id"]

    job = app.state.history_store.get_job(final["job_id"])
    assert job is not None
    assert job["filename"] == "stream.pcm"
    assert job["mode"] == "stream"
    assert job["status"] == "done"
    assert job["text"] == "你好世界"
    assert job["raw_text"] == "你好世界"


def test_ws_streaming_with_llm_polish_emits_status_before_final(tmp_path: Path) -> None:
    stream_p = _FakeStreamingProvider("stream_ok", partials=["测试一下"], final_text="测试一下")
    client, app = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok"],
        extra_providers=[stream_p],
    )

    with client.websocket_connect("/ws/transcribe?provider=stream_ok&llm_mode=polish") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_json({"type": "finish"})

        events: list[dict[str, Any]] = []
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] == "final":
                break

    types = [e["type"] for e in events]
    assert "status" in types
    assert types.index("status") < types.index("final")

    status_ev = next(e for e in events if e["type"] == "status")
    assert status_ev == {
        "type": "status",
        "stage": "polishing",
        "provider": "stream_ok",
        "raw_text": "测试一下",
    }

    final = events[-1]
    assert final["raw_text"] == "测试一下"
    assert final["refined_text"] == "[polish] 测试一下"
    assert final["text"] == "[polish] 测试一下"
    assert final["llm"]["mode"] == "polish"
    assert final["llm"]["model"] == "fake-llm"

    job = app.state.history_store.get_job(final["job_id"])
    assert job is not None
    assert job["refined_text"] == "[polish] 测试一下"
    assert job["llm_mode"] == "polish"


def test_ws_streaming_llm_error_falls_back_to_raw_text(tmp_path: Path) -> None:
    stream_p = _FakeStreamingProvider("stream_ok", partials=["原始文本"], final_text="原始文本")
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok"],
        extra_providers=[stream_p],
        refiner_fail=True,
    )

    with client.websocket_connect("/ws/transcribe?provider=stream_ok&llm_mode=polish") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_json({"type": "finish"})

        events: list[dict[str, Any]] = []
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] == "final":
                break

    final = events[-1]
    assert final["text"] == "原始文本"
    assert final["raw_text"] == "原始文本"
    assert final["refined_text"] is None
    assert final["llm"]["mode"] == "polish"
    assert "unavailable" in final["llm"]["error"]


def test_ws_streaming_cancel_aborts_and_skips_history(tmp_path: Path) -> None:
    stream_p = _FakeStreamingProvider("stream_ok", partials=["一半"], final_text="不应该保存")
    client, app = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok"],
        extra_providers=[stream_p],
    )

    with client.websocket_connect("/ws/transcribe?provider=stream_ok") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_json({"type": "cancel"})

    assert stream_p.cancelled_observed.wait(timeout=2.0)
    assert app.state.history_store.list_jobs() == []


def test_ws_non_streaming_provider_returns_unsupported_error(tmp_path: Path) -> None:
    batch_only = _FakeBatchOnlyProvider("batch_only")
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["batch_only"],
        extra_providers=[batch_only],
    )

    with client.websocket_connect("/ws/transcribe?provider=batch_only") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unsupported_provider"
        assert "does not support streaming" in err["detail"]


def test_ws_auto_respects_non_streaming_primary_provider(tmp_path: Path) -> None:
    batch_only = _FakeBatchOnlyProvider("batch_first", text="local primary")
    stream_second = _FakeStreamingProvider("stream_second", partials=["流式"], final_text="流式成功")
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["batch_first", "stream_second"],
        extra_providers=[batch_only, stream_second],
    )

    with client.websocket_connect("/ws/transcribe?provider=auto") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unsupported_provider"
        assert "batch_first" in err["detail"]
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1008

    # When primary provider IS streaming, auto selects it and succeeds
    client_ok, _ = _build_streaming_client(
        tmp_path / "stream_primary",
        enabled_providers=["stream_second", "batch_first"],
        extra_providers=[batch_only, stream_second],
    )
    with client_ok.websocket_connect("/ws/transcribe?provider=auto") as ws:
        ready = ws.receive_json()
        assert ready == {"type": "ready", "provider": "stream_second", "sample_rate": 16000}
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_json({"type": "finish"})
        final = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "final":
                final = msg
                break
    assert final is not None
    assert final["provider"] == "stream_second"
    assert final["text"] == "流式成功"


def test_ws_auto_fallback_when_stream_provider_fails(tmp_path: Path) -> None:
    failing_stream = _FakeStreamingProvider(
        "stream_fail",
        partials=[],
        final_text="",
        fail_stream=True,
        fail_batch=True,
    )
    batch_backup = _FakeBatchOnlyProvider("batch_backup", text="兜底识别成功")
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_fail", "batch_backup"],
        extra_providers=[failing_stream, batch_backup],
    )

    with client.websocket_connect("/ws/transcribe?provider=auto") as ws:
        ready = ws.receive_json()
        assert ready["provider"] == "stream_fail"
        # >= 3200 bytes required for fallback safety
        ws.send_bytes(b"\x01\x00" * 2000)
        ws.send_json({"type": "finish"})

        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["provider"] == "batch_backup"
        assert final["text"] == "兜底识别成功"
        assert batch_backup.transcribe_calls == 1


def test_ws_auto_fallback_when_stream_provider_returns_empty(tmp_path: Path) -> None:
    empty_stream = _FakeStreamingProvider(
        "stream_empty",
        partials=[],
        final_text="",
        fail_stream=False,
        fail_batch=False,
        batch_text="",
    )
    batch_backup = _FakeBatchOnlyProvider("batch_backup", text="空结果兜底成功")
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_empty", "batch_backup"],
        extra_providers=[empty_stream, batch_backup],
    )

    with client.websocket_connect("/ws/transcribe?provider=auto") as ws:
        ready = ws.receive_json()
        assert ready["provider"] == "stream_empty"
        ws.send_bytes(b"\x01\x00" * 2000)
        ws.send_json({"type": "finish"})

        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["provider"] == "batch_backup"
        assert final["text"] == "空结果兜底成功"
        assert batch_backup.transcribe_calls == 1


def test_ws_validation_errors(tmp_path: Path) -> None:
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["qwen"],
    )
    for bad_rate in (1000, 8000, 44100, 48000):
        with client.websocket_connect(f"/ws/transcribe?sample_rate={bad_rate}") as ws:
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_sample_rate"
            assert "16000" in err["detail"]
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_json()
            assert exc_info.value.code == 1008

    with client.websocket_connect("/ws/transcribe?provider=does_not_exist") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "unknown_provider"

    disabled_client, _ = _build_streaming_client(
        tmp_path / "disabled",
        enabled_providers=["qwen"],
        enable_asr=False,
    )
    with disabled_client.websocket_connect("/ws/transcribe") as ws:
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "asr_disabled"


def test_qwen_stream_transcribe_protocol_with_mock_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify QwenProvider.stream_transcribe attach, incremental partials, complete, and latency."""

    class _MockQwenWS:
        def __init__(self) -> None:
            self.sent: list[bytes] = []
            self.closed = False
            self._incoming: queue.Queue[bytes] = queue.Queue()

        def send_binary(self, payload: bytes) -> None:
            self.sent.append(payload)
            if b"/voice_assistant/channel/attach" in payload:
                self._incoming.put(
                    json.dumps({"data": {"sessionId": "sid-1", "roundId": "ro_1"}}).encode("utf-8")
                )
            elif b"/voice_assistant/channel/asr/send" in payload:
                n = sum(1 for p in self.sent if b"/voice_assistant/channel/asr/send" in p)
                if n == 1:
                    self._incoming.put(
                        json.dumps({"content": {"text": "你好"}}).encode("utf-8")
                    )
                elif n == 2:
                    self._incoming.put(
                        json.dumps({"content": {"text": "你好"}}).encode("utf-8")
                    )
                    self._incoming.put(
                        json.dumps({"content": {"text": "你好世界"}}).encode("utf-8")
                    )
            elif b"/voice_assistant/channel/asr/complete" in payload:
                self._incoming.put(
                    json.dumps(
                        {
                            "data": {"sessionId": "sid-1", "newRoundId": "ro_2"},
                            "content": {"text": "你好世界！"},
                        }
                    ).encode("utf-8")
                )

        def recv(self, timeout: float = 30.0) -> bytes:
            try:
                return self._incoming.get(timeout=min(timeout, 0.2))
            except queue.Empty as exc:
                raise TimeoutError("mock recv timeout") from exc

        def close(self) -> None:
            self.closed = True

    mock_ws = _MockQwenWS()
    monkeypatch.setattr(common, "ws_connect", lambda *args, **kwargs: mock_ws)

    provider = QwenProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []

    def feeder() -> None:
        audio_q.put(b"\x01\x00" * 1000)  # 2000 bytes (+ 6400 LEAD = 8400 -> 2 CHUNK sends + 720 remainder)
        time.sleep(0.05)
        audio_q.put(None)

    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    t.join(2.0)

    assert result.provider == "qwen"
    assert result.text == "你好世界！"
    assert partials == ["你好", "你好世界", "你好世界！"]
    assert mock_ws.closed is True
    assert any(b"/voice_assistant/channel/asr/complete" in p for p in mock_ws.sent)


def test_qwen_stream_transcribe_cancel_closes_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _SlowQwenWS:
        def __init__(self) -> None:
            self.closed = False
            self._attached = False

        def send_binary(self, payload: bytes) -> None:
            if b"/voice_assistant/channel/attach" in payload:
                self._attached = True

        def recv(self, timeout: float = 30.0) -> bytes:
            if self._attached:
                self._attached = False
                return json.dumps({"data": {"sessionId": "sid-c", "roundId": "ro_c"}}).encode("utf-8")
            time.sleep(min(timeout, 0.05))
            raise TimeoutError("timeout")

        def close(self) -> None:
            self.closed = True

    mock_ws = _SlowQwenWS()
    monkeypatch.setattr(common, "ws_connect", lambda *args, **kwargs: mock_ws)

    provider = QwenProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    cancel_ev = threading.Event()

    def trigger_cancel() -> None:
        time.sleep(0.05)
        cancel_ev.set()
        audio_q.put(None)

    t = threading.Thread(target=trigger_cancel, daemon=True)
    t.start()
    result = provider.stream_transcribe(audio_q, lambda _: None, cancel_event=cancel_ev, timeout=5.0)
    t.join(2.0)

    assert result.text == ""
    assert mock_ws.closed is True


def test_ifly_stream_transcribe_protocol_with_mock_ws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _MockIFlyWS:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self.closed = False
            self._incoming: queue.Queue[bytes] = queue.Queue()

        def send_text(self, payload: str) -> None:
            obj = json.loads(payload)
            self.sent.append(obj)
            status = obj["data"]["status"]
            if status == 0:
                self._incoming.put(
                    json.dumps(
                        {
                            "code": 0,
                            "data": {
                                "status": 1,
                                "result": {"sn": 1, "ws": [{"cw": [{"w": "讯飞"}]}]},
                            },
                        }
                    ).encode("utf-8")
                )
            elif status == 2:
                self._incoming.put(
                    json.dumps(
                        {
                            "code": 0,
                            "data": {
                                "status": 2,
                                "result": {
                                    "sn": 2,
                                    "pgs": "rpl",
                                    "rg": [1, 1],
                                    "ws": [{"cw": [{"w": "讯飞流式识别"}]}],
                                },
                            },
                        }
                    ).encode("utf-8")
                )

        def recv(self, timeout: float = 30.0) -> bytes:
            try:
                return self._incoming.get(timeout=min(timeout, 0.2))
            except queue.Empty as exc:
                raise TimeoutError("timeout") from exc

        def close(self) -> None:
            self.closed = True

    mock_ws = _MockIFlyWS()
    monkeypatch.setattr(common, "ws_connect", lambda *args, **kwargs: mock_ws)

    provider = IFlyProvider()
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 800)
    audio_q.put(None)

    result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert result.provider == "ifly"
    assert result.text == "讯飞流式识别"
    assert partials == ["讯飞", "讯飞流式识别"]
    assert mock_ws.closed is True
    assert mock_ws.sent[0]["data"]["status"] == 0
    assert mock_ws.sent[0]["business"]["vad_eos"] == 10000
    assert mock_ws.sent[-1]["data"]["status"] == 2


def test_doubao_stream_transcribe_protocol_with_mock_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeOpus:
        APPLICATION_VOIP = 2048

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def encode(self, pcm: bytes) -> bytes:
            assert len(pcm) == 640
            return b"\xaa\xbb"

        def __enter__(self) -> _FakeOpus:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _make_doubao_frame(event: str, result_obj: dict[str, Any] | None = None) -> bytes:
        pb = common.PBuf().s(4, event).v(5, 20000000)
        if result_obj is not None:
            pb = pb.s(7, json.dumps(result_obj, ensure_ascii=False))
        return bytes(pb.data)

    class _MockDoubaoWS:
        def __init__(self) -> None:
            self.sent: list[bytes] = []
            self.closed = False
            self._incoming: queue.Queue[bytes] = queue.Queue()

        def send_binary(self, payload: bytes) -> None:
            self.sent.append(payload)
            if len(self.sent) == 1:
                self._incoming.put(
                    _make_doubao_frame(
                        "TaskResponse",
                        {"results": [{"index": 0, "text": "豆包", "is_interim": True}]},
                    )
                )
            elif b"FinishSession" in payload:
                self._incoming.put(
                    _make_doubao_frame(
                        "TaskResponse",
                        {
                            "results": [
                                {
                                    "index": 0,
                                    "text": "豆包流式",
                                    "is_interim": False,
                                    "is_vad_finished": True,
                                }
                            ]
                        },
                    )
                )
                self._incoming.put(_make_doubao_frame("SessionFinished"))

        def recv(self, timeout: float = 30.0) -> bytes:
            try:
                return self._incoming.get(timeout=min(timeout, 0.2))
            except queue.Empty as exc:
                raise TimeoutError("timeout") from exc

        def close(self) -> None:
            self.closed = True

    mock_ws = _MockDoubaoWS()
    monkeypatch.setattr(common, "OpusEncoder", _FakeOpus)

    provider = DoubaoProvider(common.StateStore(tmp_path / "state"))
    monkeypatch.setattr(provider, "_connect_and_handshake", lambda timeout: (mock_ws, "rid-1"))

    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 640)  # 1280 bytes = 2 frames
    audio_q.put(None)

    result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert result.provider == "doubao"
    assert result.text == "豆包流式"
    assert partials == ["豆包", "豆包流式"]
    assert mock_ws.closed is True


def test_wetype_stream_transcribe_protocol_with_mock_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asr_hub.providers.wetype as wetype_mod

    class _FakeOpus:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def encode(self, pcm: bytes) -> bytes:
            assert len(pcm) == wetype_mod.FRAME_BYTES
            return b"\xcc\xdd"

        def __enter__(self) -> _FakeOpus:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    class _MockWeTypeClient:
        def __init__(self, store: Any, timeout: float = 45.0) -> None:
            self.opened = False
            self.closed = False
            self.calls = 0

        def open(self) -> None:
            self.opened = True

        def voice(self, payload: bytes) -> tuple[str, str]:
            self.calls += 1
            if self.calls == 1:
                return ("微信", "")
            if self.calls == 2:
                return ("微信流式", "")
            return ("微信流式", "微信流式。")

        def close(self) -> None:
            self.closed = True

    mock_client_holder: list[_MockWeTypeClient] = []

    def make_client(store: Any, timeout: float = 45.0) -> _MockWeTypeClient:
        c = _MockWeTypeClient(store, timeout)
        mock_client_holder.append(c)
        return c

    monkeypatch.setattr(common, "OpusEncoder", _FakeOpus)
    monkeypatch.setattr(wetype_mod, "_WeTypeClient", make_client)

    provider = WeTypeProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 640)
    audio_q.put(None)

    result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert result.provider == "wetype"
    assert result.text == "微信流式。"
    assert result.raw_text == "微信流式"
    assert partials == ["微信", "微信流式", "微信流式。"]
    assert mock_client_holder[0].opened is True
    assert mock_client_holder[0].closed is True


def test_baidu_stream_transcribe_protocol_with_mock_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import http.client
    import struct

    class _FakeOpus:
        APPLICATION_AUDIO = 2049

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def encode_baidu(self, pcm: bytes) -> bytes:
            assert len(pcm) == 640
            return b"\x00\x00\x00\x02\x00\x00\x00\x01\xee\xff"

        def __enter__(self) -> _FakeOpus:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _baidu_down_frame(typ: int, obj: dict[str, Any]) -> bytes:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return struct.pack("<I", len(body) + 1) + bytes([typ]) + body

    down_queue: queue.Queue[bytes] = queue.Queue()
    partial_frame = _baidu_down_frame(1, {"result": {"word": ["百度"]}, "err_no": 0})
    final_frame = _baidu_down_frame(
        1,
        {
            "result": {"word": ["百度流式"]},
            "err_no": 0,
            "result_type": "TS_RESULT_TYPE_ONEBSET",
        },
    )

    class _FakeResp:
        status = 200

        def __init__(self) -> None:
            self._buf = bytearray()

        def read(self, n: int) -> bytes:
            while len(self._buf) < n:
                try:
                    chunk = down_queue.get(timeout=2.0)
                except queue.Empty:
                    return b""
                self._buf.extend(chunk)
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

    class _FakeHTTPSConn:
        def __init__(self, host: str, timeout: float = 15.0) -> None:
            self.sent: list[bytes] = []
            self.closed = False
            self.sock = None

        def request(self, *args: Any, **kwargs: Any) -> None:
            pass

        def getresponse(self) -> _FakeResp:
            return _FakeResp()

        def putrequest(self, *args: Any, **kwargs: Any) -> None:
            pass

        def putheader(self, *args: Any, **kwargs: Any) -> None:
            pass

        def endheaders(self) -> None:
            pass

        def send(self, data: bytes) -> None:
            self.sent.append(data)
            if len(self.sent) == 3:
                down_queue.put(partial_frame)
            if data == b"0\r\n\r\n":
                down_queue.put(final_frame)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(common, "OpusEncoder", _FakeOpus)
    monkeypatch.setattr(http.client, "HTTPSConnection", _FakeHTTPSConn)

    provider = BaiduProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 640)
    audio_q.put(None)

    result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert result.provider == "baidu"
    assert result.text == "百度流式"
    assert partials == ["百度", "百度流式"]


# ── P1 Regression Tests ─────────────────────────────────────────────────


def test_ws_early_provider_exit_triggers_fallback_with_full_pcm(tmp_path: Path) -> None:
    """Provider returning/exiting before EOF must NOT truncate; fallback receives full PCM."""
    recorded_fallback_pcm: list[bytes] = []

    class _EarlyExitStreamProvider(BaseASRProvider):
        name = "early_exit"
        label = "Early Exit"
        description = "Exits after first chunk before None"
        supports_streaming = True

        def __init__(self) -> None:
            self.exited = threading.Event()

        def transcribe(
            self,
            pcm_bytes: bytes,
            sample_rate: int = 16000,
            timeout: float = 45.0,
        ) -> ASRResult:
            recorded_fallback_pcm.append(pcm_bytes)
            return ASRResult(text="完整兜底全文", provider=self.name, latency_ms=11)

        def stream_transcribe(
            self,
            audio_queue: queue.Queue[bytes | None],
            on_partial: Callable[[str], None],
            sample_rate: int = 16000,
            timeout: float = 45.0,
            cancel_event: threading.Event | None = None,
        ) -> ASRResult:
            chunk = audio_queue.get(timeout=2.0)
            assert chunk is not None
            on_partial("截断一半")
            self.exited.set()
            # Improperly returns early before receiving None sentinel
            return ASRResult(text="截断一半", provider=self.name, latency_ms=5)

    early_p = _EarlyExitStreamProvider()
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["early_exit"],
        extra_providers=[early_p],
    )

    chunk1 = b"\x01\x00" * 1000  # 2000B
    chunk2 = b"\x02\x00" * 1000  # 2000B -> total 4000B >= 3200B
    with client.websocket_connect("/ws/transcribe?provider=early_exit") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(chunk1)
        assert early_p.exited.wait(timeout=2.0)
        # Allow event loop to mark provider_task done before sending chunk2
        time.sleep(0.05)
        ws.send_bytes(chunk2)
        ws.send_json({"type": "finish"})

        final = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "final":
                final = msg
                break

    assert final is not None
    assert final["text"] == "完整兜底全文"
    assert recorded_fallback_pcm == [chunk1 + chunk2]


def test_qwen_early_upstream_close_before_eof_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cloud providers must raise instead of returning partial text if upstream ends before EOF."""

    class _EarlyEndQwenWS:
        def __init__(self) -> None:
            self.closed = False
            self._incoming: queue.Queue[bytes] = queue.Queue()

        def send_binary(self, payload: bytes) -> None:
            if b"/voice_assistant/channel/attach" in payload:
                self._incoming.put(
                    json.dumps({"data": {"sessionId": "sid-e", "roundId": "ro_e"}}).encode("utf-8")
                )
            elif b"/voice_assistant/channel/asr/send" in payload:
                # Server prematurely finishes round before client sends EOF / complete
                self._incoming.put(
                    json.dumps(
                        {
                            "data": {"sessionId": "sid-e", "newRoundId": "ro_e2"},
                            "content": {"text": "半截话"},
                        }
                    ).encode("utf-8")
                )

        def recv(self, timeout: float = 30.0) -> bytes:
            try:
                return self._incoming.get(timeout=min(timeout, 0.2))
            except queue.Empty as exc:
                raise TimeoutError("timeout") from exc

        def close(self) -> None:
            self.closed = True

    mock_ws = _EarlyEndQwenWS()
    monkeypatch.setattr(common, "ws_connect", lambda *args, **kwargs: mock_ws)

    provider = QwenProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 1000)  # never put None before upstream closes

    with pytest.raises(RuntimeError, match="stream ended before EOF"):
        provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert partials == ["半截话"]
    assert mock_ws.closed is True


def test_baidu_stream_real_http_response_pause_and_prompt_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real http.client.HTTPResponse over socketpair: >0.6s pause works and cancel exits <1s."""
    import http.client
    import socket as sock_mod
    import struct

    class _FakeOpus:
        APPLICATION_AUDIO = 2049

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def encode_baidu(self, pcm: bytes) -> bytes:
            return b"\x00\x00\x00\x02\x00\x00\x00\x01\xee\xff"

        def __enter__(self) -> _FakeOpus:
            return self

        def __exit__(self, *_: object) -> None:
            pass

    def _baidu_down_frame(typ: int, obj: dict[str, Any]) -> bytes:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        return struct.pack("<I", len(body) + 1) + bytes([typ]) + body

    monkeypatch.setattr(common, "OpusEncoder", _FakeOpus)

    # (a) >0.6s pause between HTTP headers and body must NOT trigger SocketIO._timeout_occurred
    client_sock, server_sock = sock_mod.socketpair()
    client_sock.settimeout(0.25)  # would trip SocketIO._timeout_occurred if settimeout(None) missing
    eof_uploaded = threading.Event()
    down_conn_used = [False]

    class _SocketPairPauseConn:
        def __init__(self, host: str, timeout: float = 15.0) -> None:
            self.sock: sock_mod.socket | None = None
            self._is_down = False

        def request(self, *args: Any, **kwargs: Any) -> None:
            self._is_down = True
            down_conn_used[0] = True
            self.sock = client_sock

        def getresponse(self) -> http.client.HTTPResponse:
            assert self.sock is not None
            resp = http.client.HTTPResponse(self.sock, method="POST")
            resp.begin()
            return resp

        def putrequest(self, *args: Any, **kwargs: Any) -> None:
            pass

        def putheader(self, *args: Any, **kwargs: Any) -> None:
            pass

        def endheaders(self) -> None:
            pass

        def send(self, data: bytes) -> None:
            if data == b"0\r\n\r\n":
                eof_uploaded.set()

        def close(self) -> None:
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None

    def server_pause_flow() -> None:
        try:
            server_sock.sendall(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\r\n"
            )
            # Pause > 0.6s (exceeds initial 0.25s socket timeout) before first body frame
            time.sleep(0.65)
            server_sock.sendall(
                _baidu_down_frame(1, {"result": {"word": ["百度暂停"]}, "err_no": 0})
            )
            eof_uploaded.wait(timeout=3.0)
            server_sock.sendall(
                _baidu_down_frame(
                    1,
                    {
                        "result": {"word": ["百度暂停恢复"]},
                        "err_no": 0,
                        "result_type": "TS_RESULT_TYPE_ONEBSET",
                    },
                )
            )
        finally:
            try:
                server_sock.close()
            except OSError:
                pass

    monkeypatch.setattr(http.client, "HTTPSConnection", _SocketPairPauseConn)
    provider = BaiduProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []

    srv = threading.Thread(target=server_pause_flow, daemon=True)
    srv.start()

    def feeder() -> None:
        audio_q.put(b"\x01\x00" * 640)
        time.sleep(0.75)
        audio_q.put(None)

    ft = threading.Thread(target=feeder, daemon=True)
    ft.start()
    res = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    ft.join(2.0)
    srv.join(2.0)

    assert down_conn_used[0] is True
    assert res.text == "百度暂停恢复"
    assert partials == ["百度暂停", "百度暂停恢复"]

    # (b) Cancel while real HTTPResponse.read() is blocked wakes via SHUT_RDWR and exits < 1.0s
    c_sock2, s_sock2 = sock_mod.socketpair()
    headers_sent = threading.Event()

    class _SocketPairBlockConn:
        def __init__(self, host: str, timeout: float = 15.0) -> None:
            self.sock: sock_mod.socket | None = None

        def request(self, *args: Any, **kwargs: Any) -> None:
            self.sock = c_sock2

        def getresponse(self) -> http.client.HTTPResponse:
            assert self.sock is not None
            resp = http.client.HTTPResponse(self.sock, method="POST")
            resp.begin()
            return resp

        def putrequest(self, *args: Any, **kwargs: Any) -> None:
            pass

        def putheader(self, *args: Any, **kwargs: Any) -> None:
            pass

        def endheaders(self) -> None:
            pass

        def send(self, data: bytes) -> None:
            pass

        def close(self) -> None:
            if self.sock is not None:
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = None

    def server_block_flow() -> None:
        s_sock2.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n\r\n")
        headers_sent.set()
        # Keep server_sock open without writing any body bytes so client blocks in recv()
        time.sleep(2.0)
        try:
            s_sock2.close()
        except OSError:
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", _SocketPairBlockConn)
    srv2 = threading.Thread(target=server_block_flow, daemon=True)
    srv2.start()

    audio_q2: queue.Queue[bytes | None] = queue.Queue()
    cancel_ev = threading.Event()

    def trigger_cancel() -> None:
        assert headers_sent.wait(timeout=2.0)
        time.sleep(0.08)
        cancel_ev.set()
        audio_q2.put(None)

    ct = threading.Thread(target=trigger_cancel, daemon=True)
    ct.start()
    t0 = time.monotonic()
    res2 = provider.stream_transcribe(
        audio_q2,
        lambda _: None,
        sample_rate=16000,
        timeout=5.0,
        cancel_event=cancel_ev,
    )
    elapsed = time.monotonic() - t0
    ct.join(2.0)
    try:
        s_sock2.close()
    except OSError:
        pass

    assert res2.text == ""
    assert elapsed < 1.0


def test_qwen_post_eof_error_with_partial_raises_instead_of_truncating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upstream socket error after complete (before newRoundId) must raise even if partial text exists."""

    class _DropAfterCompleteQwenWS:
        def __init__(self) -> None:
            self.closed = False
            self._incoming: queue.Queue[bytes | Exception] = queue.Queue()

        def send_binary(self, payload: bytes) -> None:
            if b"/voice_assistant/channel/attach" in payload:
                self._incoming.put(
                    json.dumps({"data": {"sessionId": "sid-d", "roundId": "ro_d"}}).encode("utf-8")
                )
            elif b"/voice_assistant/channel/asr/send" in payload:
                self._incoming.put(
                    json.dumps({"content": {"text": "前半句"}}).encode("utf-8")
                )
            elif b"/voice_assistant/channel/asr/complete" in payload:
                # Simulate upstream connection drop before newRoundId confirmation
                self._incoming.put(ConnectionError("upstream reset before newRoundId"))

        def recv(self, timeout: float = 30.0) -> bytes:
            try:
                item = self._incoming.get(timeout=min(timeout, 0.2))
            except queue.Empty as exc:
                raise TimeoutError("timeout") from exc
            if isinstance(item, Exception):
                raise item
            return item

        def close(self) -> None:
            self.closed = True

    mock_ws = _DropAfterCompleteQwenWS()
    monkeypatch.setattr(common, "ws_connect", lambda *args, **kwargs: mock_ws)

    provider = QwenProvider(common.StateStore(tmp_path / "state"))
    audio_q: queue.Queue[bytes | None] = queue.Queue()
    partials: list[str] = []
    audio_q.put(b"\x01\x00" * 1000)
    audio_q.put(None)

    with pytest.raises(ConnectionError, match="upstream reset before newRoundId"):
        provider.stream_transcribe(audio_q, partials.append, sample_rate=16000, timeout=5.0)
    assert partials == ["前半句"]
    assert mock_ws.closed is True


def test_ws_cancel_after_finish_during_polishing_aborts_and_skips_history(tmp_path: Path) -> None:
    """Sending cancel AFTER finish while polishing must abort refiner and skip history."""
    refiner_started = asyncio.Event()
    refiner_cancelled = threading.Event()

    class _SlowRefiner(LLMRefiner):
        def is_configured(self) -> bool:
            return True

        async def refine(
            self,
            text: str,
            mode: str = "polish",
            custom_prompt: str | None = None,
            glossary_terms: list[str] | None = None,
        ) -> RefineResult:
            refiner_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                refiner_cancelled.set()
                raise
            return RefineResult(text=f"[polish] {text}", mode=mode, model="slow-llm", latency_ms=100)

    stream_p = _FakeStreamingProvider("stream_ok", partials=["原始文本"], final_text="原始文本")
    cfg_llm = LLMConfig(enabled=True, api_key="sk-testsecret1234", model="slow-llm")
    client, app = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok"],
        extra_providers=[stream_p],
        custom_refiner=_SlowRefiner(cfg_llm),
    )

    with client.websocket_connect("/ws/transcribe?provider=stream_ok&llm_mode=polish") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * 1600)
        ws.send_json({"type": "finish"})

        # Drain partials until polishing status arrives
        status_msg = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "status":
                status_msg = msg
                break
        assert status_msg == {
            "type": "status",
            "stage": "polishing",
            "provider": "stream_ok",
            "raw_text": "原始文本",
        }

        # Cancel AFTER finish while refiner is in-flight
        ws.send_json({"type": "cancel"})

        # Server must close cleanly (1000) without sending final
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1000

    assert refiner_cancelled.wait(timeout=2.0)
    assert app.state.history_store.list_jobs() == []


def test_ws_audio_too_large_returns_1009_without_fallback_or_history(tmp_path: Path) -> None:
    """Exceeding max_pcm_bytes aborts immediately with audio_too_large (1009), no fallback/history."""
    stream_p = _FakeStreamingProvider("stream_ok", partials=["很长"], final_text="不应该返回")
    batch_backup = _FakeBatchOnlyProvider("batch_backup", text="不应兜底")
    client, app = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_ok", "batch_backup"],
        extra_providers=[stream_p, batch_backup],
        max_upload_mb=1,  # 1 MiB limit
    )

    with client.websocket_connect("/ws/transcribe?provider=auto") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * (300 * 1024))  # 600 KiB
        ws.send_bytes(b"\x01\x00" * (300 * 1024))  # +600 KiB = 1200 KiB > 1 MiB

        err = None
        while True:
            msg = ws.receive_json()
            if msg["type"] == "error":
                err = msg
                break
        assert err is not None
        assert err["code"] == "audio_too_large"
        with pytest.raises(WebSocketDisconnect) as exc_info:
            ws.receive_json()
        assert exc_info.value.code == 1009

    assert stream_p.cancelled_observed.wait(timeout=2.0)
    assert batch_backup.transcribe_calls == 0
    assert app.state.history_store.list_jobs() == []


def test_ws_silent_audio_auto_returns_empty_final_without_error(tmp_path: Path) -> None:
    """Silent audio where stream + all auto providers return empty emits final(text='') not error."""
    silent_stream = _FakeStreamingProvider(
        "stream_silent",
        partials=[],
        final_text="",
        fail_stream=False,
        fail_batch=False,
        batch_text="",
    )
    silent_backup = _FakeBatchOnlyProvider("batch_silent", text="", fail=False)
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["stream_silent", "batch_silent"],
        extra_providers=[silent_stream, silent_backup],
    )

    with client.websocket_connect("/ws/transcribe?provider=auto") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x00\x00" * 2000)  # 4000B silence
        ws.send_json({"type": "finish"})

        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["text"] == ""
        assert final["raw_text"] == ""
        assert final["provider"] == "stream_silent"
        assert silent_backup.transcribe_calls == 1


def test_ws_explicit_provider_fallback_recovers_on_stream_failure(tmp_path: Path) -> None:
    """Explicit provider streaming failure falls back to transcribe_single on same provider."""
    flaky_stream = _FakeStreamingProvider(
        "qwen_flaky",
        partials=[],
        final_text="",
        fail_stream=True,
        fail_batch=False,
        batch_text="显式引擎兜底恢复",
    )
    client, _ = _build_streaming_client(
        tmp_path,
        enabled_providers=["qwen_flaky"],
        extra_providers=[flaky_stream],
    )

    with client.websocket_connect("/ws/transcribe?provider=qwen_flaky") as ws:
        assert ws.receive_json()["type"] == "ready"
        ws.send_bytes(b"\x01\x00" * 2000)
        ws.send_json({"type": "finish"})

        final = ws.receive_json()
        assert final["type"] == "final"
        assert final["provider"] == "qwen_flaky"
        assert final["text"] == "显式引擎兜底恢复"
