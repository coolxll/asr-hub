"""Offline mocked unit tests for official cloud streaming ASR providers.

Covers DashScopeProvider, DeepgramProvider, and VolcengineASRProvider without
making any live network calls.
"""

from __future__ import annotations

import gzip
import json
import queue
import struct
import threading
import time
import urllib.parse
from typing import Any

import httpx
import pytest

from asr_hub.config import DashScopeASRConfig, DeepgramASRConfig, VolcengineASRConfig
from asr_hub.providers import _common as common
from asr_hub.providers import deepgram as deepgram_mod
from asr_hub.providers.dashscope import (
    DashScopeProvider,
    build_finish_task_message,
    build_run_task_message,
)
from asr_hub.providers.deepgram import DeepgramProvider
from asr_hub.providers.volcengine import (
    COMPRESS_GZIP,
    COMPRESS_NONE,
    FLAG_NEG_SEQUENCE,
    FLAG_NEG_WITH_SEQUENCE,
    FLAG_NO_SEQUENCE,
    FLAG_POS_SEQUENCE,
    MSG_TYPE_AUDIO_ONLY_REQUEST,
    MSG_TYPE_FULL_CLIENT_REQUEST,
    MSG_TYPE_FULL_SERVER_RESPONSE,
    MSG_TYPE_SERVER_ERROR,
    SERIAL_JSON,
    VolcengineASRProvider,
    build_audio_frame,
    build_full_client_request,
    build_header,
    parse_server_response,
)


class _ScriptedWS:
    """Thread-safe scripted WebSocket mock matching ``_common.WebSocket``."""

    def __init__(self, on_send: Any = None) -> None:
        self.sent_text: list[str] = []
        self.sent_binary: list[bytes] = []
        self.closed = False
        self.incoming: queue.Queue[bytes | Exception] = queue.Queue()
        self._on_send = on_send

    def push_json(self, obj: dict[str, Any]) -> None:
        self.incoming.put(json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def push_bytes(self, data: bytes) -> None:
        self.incoming.put(data)

    def push_error(self, exc: Exception) -> None:
        self.incoming.put(exc)

    def send_text(self, text: str) -> None:
        self.sent_text.append(text)
        if self._on_send is not None:
            self._on_send(self, "text", text)

    def send_binary(self, payload: bytes) -> None:
        self.sent_binary.append(payload)
        if self._on_send is not None:
            self._on_send(self, "binary", payload)

    def recv(self, timeout: float = 30.0) -> bytes:
        try:
            item = self.incoming.get(timeout=min(timeout, 0.2))
        except queue.Empty as exc:
            raise TimeoutError("mock ws timeout") from exc
        if isinstance(item, Exception):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


def _make_volc_response_frame(
    payload_obj: dict[str, Any],
    *,
    flags: int = FLAG_NO_SEQUENCE,
    sequence: int | None = None,
    compress: bool = True,
) -> bytes:
    raw = json.dumps(payload_obj, ensure_ascii=False).encode("utf-8")
    body = gzip.compress(raw) if compress else raw
    header = build_header(
        MSG_TYPE_FULL_SERVER_RESPONSE,
        flags,
        SERIAL_JSON,
        COMPRESS_GZIP if compress else COMPRESS_NONE,
    )
    seq_bytes = struct.pack(">i", sequence) if (flags & FLAG_POS_SEQUENCE) and sequence is not None else b""
    return header + seq_bytes + struct.pack(">I", len(body)) + body


def _make_volc_error_frame(
    error_code: int,
    message: str | dict[str, Any],
    *,
    compress: bool = False,
) -> bytes:
    raw = (
        json.dumps(message, ensure_ascii=False).encode("utf-8")
        if isinstance(message, dict)
        else message.encode("utf-8")
    )
    body = gzip.compress(raw) if compress else raw
    header = build_header(
        MSG_TYPE_SERVER_ERROR,
        FLAG_NO_SEQUENCE,
        SERIAL_JSON,
        COMPRESS_GZIP if compress else COMPRESS_NONE,
    )
    return header + struct.pack(">II", error_code, len(body)) + body


# ------------------------------------------------------------------ DashScope


class TestDashScopeProvider:
    def test_metadata_and_availability(self) -> None:
        p_disabled = DashScopeProvider(DashScopeASRConfig(enabled=False, api_key="test-key"))
        assert p_disabled.name == "dashscope"
        assert p_disabled.label == "阿里云百炼 DashScope (流式)"
        assert p_disabled.kind == "remote"
        assert p_disabled.supports_streaming is True
        ok, reason = p_disabled.is_available()
        assert ok is False
        assert reason and "Disabled" in reason

        p_no_key = DashScopeProvider(DashScopeASRConfig(enabled=True, api_key="   "))
        ok, reason = p_no_key.is_available()
        assert ok is False
        assert reason and "api_key" in reason

        p_ready = DashScopeProvider(DashScopeASRConfig(enabled=True, api_key="test-key"))
        assert p_ready.is_available() == (True, None)

    def test_protocol_message_builders(self) -> None:
        run_msg = build_run_task_message(
            "task123",
            model="paraformer-realtime-v2",
            sample_rate=16000,
            vocabulary_id="vocab-42",
            language_hints=["zh", "en"],
        )
        assert run_msg["header"] == {
            "action": "run-task",
            "task_id": "task123",
            "streaming": "duplex",
        }
        assert run_msg["payload"]["model"] == "paraformer-realtime-v2"
        assert run_msg["payload"]["parameters"] == {
            "format": "pcm",
            "sample_rate": 16000,
            "vocabulary_id": "vocab-42",
            "language_hints": ["zh", "en"],
        }

        minimal = build_run_task_message(
            "task456",
            model="fun-asr-realtime",
            sample_rate=8000,
            vocabulary_id="",
            language_hints=[],
        )
        assert "vocabulary_id" not in minimal["payload"]["parameters"]
        assert "language_hints" not in minimal["payload"]["parameters"]

        finish_msg = build_finish_task_message("task123")
        assert finish_msg == {
            "header": {
                "action": "finish-task",
                "task_id": "task123",
                "streaming": "duplex",
            },
            "payload": {"input": {}},
        }

    def test_batch_transcribe_protocol_and_headers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        captured_connect: dict[str, Any] = {}

        def on_send(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text":
                msg = json.loads(payload)
                action = msg["header"]["action"]
                tid = msg["header"]["task_id"]
                if action == "run-task":
                    ws.push_json({"header": {"event": "task-started", "task_id": tid}, "payload": {}})
                elif action == "finish-task":
                    ws.push_json(
                        {
                            "header": {"event": "result-generated", "task_id": tid},
                            "payload": {
                                "output": {
                                    "sentence": {
                                        "text": "你好世界。",
                                        "sentence_end": True,
                                    }
                                }
                            },
                        }
                    )
                    ws.push_json({"header": {"event": "task-finished", "task_id": tid}, "payload": {}})

        mock_ws = _ScriptedWS(on_send=on_send)

        def fake_connect(url: str, headers: Any = (), timeout: float = 10.0) -> _ScriptedWS:
            captured_connect["url"] = url
            captured_connect["headers"] = list(headers)
            captured_connect["timeout"] = timeout
            return mock_ws

        monkeypatch.setattr(common, "ws_connect", fake_connect)

        cfg = DashScopeASRConfig(
            enabled=True,
            api_key="test-dashscope-key",
            base_url="https://dashscope.aliyuncs.com/api-ws/v1/inference",
            model="paraformer-realtime-v2",
            vocabulary_id="vocab-01",
            language_hints=["zh", "en"],
        )
        provider = DashScopeProvider(cfg)
        pcm = b"\x01\x02" * 2400  # 4800 bytes -> 2 binary frames (3200 + 1600)
        result = provider.transcribe(pcm, sample_rate=16000, timeout=20.0)

        assert result.text == "你好世界。"
        assert result.provider == "dashscope"
        assert captured_connect["url"] == "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
        assert ("Authorization", "bearer test-dashscope-key") in captured_connect["headers"]
        assert len(mock_ws.sent_text) == 2
        run_payload = json.loads(mock_ws.sent_text[0])
        assert run_payload["header"]["action"] == "run-task"
        assert run_payload["payload"]["parameters"]["vocabulary_id"] == "vocab-01"
        assert run_payload["payload"]["parameters"]["language_hints"] == ["zh", "en"]
        assert json.loads(mock_ws.sent_text[1])["header"]["action"] == "finish-task"
        assert b"".join(mock_ws.sent_binary) == pcm
        assert mock_ws.closed is True

        # Empty PCM returns immediately without connecting
        assert provider.transcribe(b"").text == ""

    def test_stream_transcribe_partials_and_multisegment_accumulation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def on_send(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text":
                msg = json.loads(payload)
                action = msg["header"]["action"]
                tid = msg["header"]["task_id"]
                if action == "run-task":
                    ws.push_json({"header": {"event": "task-started", "task_id": tid}, "payload": {}})
                elif action == "finish-task":
                    ws.push_json(
                        {
                            "header": {"event": "result-generated", "task_id": tid},
                            "payload": {
                                "output": {"sentence": {"text": "today is great.", "sentence_end": True}}
                            },
                        }
                    )
                    ws.push_json({"header": {"event": "task-finished", "task_id": tid}, "payload": {}})
            elif kind == "binary" and len(ws.sent_binary) == 1:
                ws.push_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": {"heartbeat": True, "text": ""}}},
                    }
                )
                ws.push_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": {"text": "Hello", "sentence_end": False}}},
                    }
                )
                # Duplicate partial should be deduplicated
                ws.push_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": {"text": "Hello", "sentence_end": False}}},
                    }
                )
                ws.push_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": {"text": "Hello world.", "sentence_end": True}}},
                    }
                )
                ws.push_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": {"text": "today", "sentence_end": False}}},
                    }
                )

        mock_ws = _ScriptedWS(on_send=on_send)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: mock_ws)

        provider = DashScopeProvider(DashScopeASRConfig(enabled=True, api_key="test-key"))
        audio_q: queue.Queue[bytes | None] = queue.Queue()
        audio_q.put(b"\x00\x01" * 1600)
        audio_q.put(b"\x00\x02" * 800)
        audio_q.put(None)

        partials: list[str] = []
        result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000)

        assert partials == [
            "Hello",
            "Hello world.",
            "Hello world. today",
            "Hello world. today is great.",
        ]
        assert result.text == "Hello world. today is great."
        assert result.provider == "dashscope"

    def test_stream_cancel_and_error_handling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = DashScopeProvider(DashScopeASRConfig(enabled=True, api_key="test-key"))

        # Pre-set cancel returns immediately without connecting
        called = {"connect": 0}
        monkeypatch.setattr(
            common,
            "ws_connect",
            lambda *a, **kw: called.__setitem__("connect", called["connect"] + 1),
        )
        preset_cancel = threading.Event()
        preset_cancel.set()
        res = provider.stream_transcribe(queue.Queue(), lambda _: None, cancel_event=preset_cancel)
        assert res.text == ""
        assert called["connect"] == 0

        # Mid-stream cancel closes WS promptly
        def on_send_start(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text" and json.loads(payload)["header"]["action"] == "run-task":
                ws.push_json({"header": {"event": "task-started"}, "payload": {}})

        cancel_ws = _ScriptedWS(on_send=on_send_start)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: cancel_ws)
        cancel_ev = threading.Event()
        audio_q: queue.Queue[bytes | None] = queue.Queue()

        def trigger_cancel() -> None:
            time.sleep(0.05)
            cancel_ev.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        res2 = provider.stream_transcribe(audio_q, lambda _: None, cancel_event=cancel_ev)
        t.join(1.0)
        assert res2.text == ""
        assert cancel_ws.closed is True

        # task-failed raises RuntimeError
        def on_send_fail(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text" and json.loads(payload)["header"]["action"] == "run-task":
                ws.push_json(
                    {
                        "header": {
                            "event": "task-failed",
                            "error_code": "InvalidParameter",
                            "error_message": "bad model name",
                        },
                        "payload": {},
                    }
                )

        fail_ws = _ScriptedWS(on_send=on_send_fail)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: fail_ws)
        with pytest.raises(RuntimeError, match="InvalidParameter.*bad model name"):
            provider.transcribe(b"\x00\x00" * 1600)

        # Mid-stream task-failed after partial raises instead of truncating
        def on_send_post_fail(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text":
                action = json.loads(payload)["header"]["action"]
                if action == "run-task":
                    ws.push_json({"header": {"event": "task-started"}, "payload": {}})
                elif action == "finish-task":
                    ws.push_json(
                        {
                            "header": {"event": "result-generated"},
                            "payload": {"output": {"sentence": {"text": "半截", "sentence_end": False}}},
                        }
                    )
                    ws.push_json(
                        {
                            "header": {
                                "event": "task-failed",
                                "error_code": "InternalError",
                                "error_message": "upstream crash",
                            },
                            "payload": {},
                        }
                    )

        post_fail_ws = _ScriptedWS(on_send=on_send_post_fail)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: post_fail_ws)
        q2: queue.Queue[bytes | None] = queue.Queue()
        q2.put(b"\x01\x02" * 1600)
        q2.put(None)
        with pytest.raises(RuntimeError, match="upstream crash"):
            provider.stream_transcribe(q2, lambda _: None)

    def test_unconfirmed_eof_timeout_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def on_send_no_finish(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text":
                action = json.loads(payload)["header"]["action"]
                if action == "run-task":
                    ws.push_json({"header": {"event": "task-started"}, "payload": {}})
                elif action == "finish-task":
                    # Partial arrives, but task-finished never arrives
                    ws.push_json(
                        {
                            "header": {"event": "result-generated"},
                            "payload": {"output": {"sentence": {"text": "未完成", "sentence_end": False}}},
                        }
                    )

        hang_ws = _ScriptedWS(on_send=on_send_no_finish)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: hang_ws)

        provider = DashScopeProvider(DashScopeASRConfig(enabled=True, api_key="test-key"))
        q: queue.Queue[bytes | None] = queue.Queue()
        q.put(b"\x01\x02" * 1600)
        q.put(None)

        with pytest.raises(TimeoutError, match="task-finished"):
            provider.stream_transcribe(q, lambda _: None, timeout=0.15)
        assert hang_ws.closed is True


# ------------------------------------------------------------------ Deepgram


class TestDeepgramProvider:
    def test_metadata_and_availability(self) -> None:
        p_disabled = DeepgramProvider(DeepgramASRConfig(enabled=False, api_key="test-dg"))
        assert p_disabled.name == "deepgram"
        assert p_disabled.label == "Deepgram (Nova 流式)"
        assert p_disabled.kind == "remote"
        assert p_disabled.supports_streaming is True
        ok, reason = p_disabled.is_available()
        assert ok is False
        assert reason and "Disabled" in reason

        p_no_key = DeepgramProvider(DeepgramASRConfig(enabled=True, api_key=""))
        ok, reason = p_no_key.is_available()
        assert ok is False
        assert reason and "api_key" in reason

        p_ready = DeepgramProvider(DeepgramASRConfig(enabled=True, api_key="test-dg"))
        assert p_ready.is_available() == (True, None)

    def test_normalize_listen_url_handles_schemeless_and_rejects_empty_host(self) -> None:
        assert (
            deepgram_mod._normalize_listen_url("api.deepgram.com", websocket=False)
            == "https://api.deepgram.com/v1/listen"
        )
        assert (
            deepgram_mod._normalize_listen_url("api.deepgram.com", websocket=True)
            == "wss://api.deepgram.com/v1/listen"
        )
        assert (
            deepgram_mod._normalize_listen_url("localhost:8080/custom", websocket=False)
            == "https://localhost:8080/custom/v1/listen"
        )
        assert (
            deepgram_mod._normalize_listen_url("localhost:8080/v1", websocket=True)
            == "wss://localhost:8080/v1/listen"
        )
        for bad_url in ("https://", "wss://", "/v1/listen", "https://:8080"):
            with pytest.raises(ValueError, match="missing host"):
                deepgram_mod._normalize_listen_url(bad_url, websocket=False)

    def test_batch_transcribe_with_keyterms_and_headers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class _FakeResponse:
            def __init__(self, data: dict[str, Any], status_code: int = 200) -> None:
                self._data = data
                self.status_code = status_code

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    req = httpx.Request("POST", "https://api.deepgram.com/v1/listen")
                    resp = httpx.Response(self.status_code, request=req)
                    raise httpx.HTTPStatusError("http error", request=req, response=resp)

            def json(self) -> dict[str, Any]:
                return self._data

        class _FakeClient:
            def __init__(self, timeout: float = 45.0) -> None:
                captured["timeout"] = timeout

            def __enter__(self) -> _FakeClient:
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def post(
                self,
                url: str,
                *,
                headers: dict[str, str],
                params: list[tuple[str, str]],
                content: bytes,
            ) -> _FakeResponse:
                captured["url"] = url
                captured["headers"] = headers
                captured["params"] = params
                captured["content"] = content
                return _FakeResponse(
                    {
                        "results": {
                            "channels": [
                                {"alternatives": [{"transcript": "Hello Deepgram Nova-3."}]}
                            ]
                        }
                    }
                )

        monkeypatch.setattr(httpx, "Client", _FakeClient)

        cfg = DeepgramASRConfig(
            enabled=True,
            api_key="test-dg-token",
            base_url="https://api.deepgram.com",
            model="nova-3",
            language="multi",
            smart_format=True,
            timeout_seconds=30.0,
        )
        provider = DeepgramProvider(cfg, glossary_terms=["ASRHub", "错误词=>Deepgram"])
        pcm = b"\x10\x20" * 800
        result = provider.transcribe(pcm, sample_rate=16000, timeout=45.0)

        assert result.text == "Hello Deepgram Nova-3."
        assert result.provider == "deepgram"
        assert captured["url"] == "https://api.deepgram.com/v1/listen"
        assert captured["headers"]["Authorization"] == "Token test-dg-token"
        assert captured["content"] == pcm
        assert captured["timeout"] == 30.0
        params = captured["params"]
        assert ("model", "nova-3") in params
        assert ("language", "multi") in params
        assert ("smart_format", "true") in params
        assert ("encoding", "linear16") in params
        assert ("sample_rate", "16000") in params
        assert ("channels", "1") in params
        assert ("keyterm", "ASRHub") in params
        assert ("keyterm", "Deepgram") in params

        # Nova-2 should NOT send keyterm params
        cfg_nova2 = DeepgramASRConfig(
            enabled=True,
            api_key="test-dg-token",
            model="nova-2",
        )
        p_nova2 = DeepgramProvider(cfg_nova2, glossary_terms=["ASRHub"])
        p_nova2.transcribe(pcm, sample_rate=16000)
        assert not any(k == "keyterm" for k, _ in captured["params"])

    def test_stream_transcribe_accumulation_close_and_url_scheme(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def on_send(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "binary" and len(ws.sent_binary) == 1:
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "hello"}]},
                    }
                )
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": True,
                        "channel": {"alternatives": [{"transcript": "Hello world."}]},
                    }
                )
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "How are"}]},
                    }
                )
            elif kind == "text":
                obj = json.loads(payload)
                if obj.get("type") == "CloseStream":
                    ws.push_json(
                        {
                            "type": "Results",
                            "is_final": True,
                            "channel": {"alternatives": [{"transcript": "How are you?"}]},
                        }
                    )
                    ws.push_json({"type": "Metadata", "request_id": "req-1"})

        mock_ws = _ScriptedWS(on_send=on_send)

        def fake_connect(url: str, headers: Any = (), timeout: float = 10.0) -> _ScriptedWS:
            captured["url"] = url
            captured["headers"] = list(headers)
            return mock_ws

        monkeypatch.setattr(common, "ws_connect", fake_connect)

        cfg = DeepgramASRConfig(
            enabled=True,
            api_key="test-dg-stream",
            base_url="http://localhost:8080",
            model="nova-3",
            language="en",
            smart_format=True,
        )
        provider = DeepgramProvider(cfg, glossary_terms=["Deepgram"])
        audio_q: queue.Queue[bytes | None] = queue.Queue()
        audio_q.put(b"\x01\x02" * 1600)
        audio_q.put(b"\x03\x04" * 400)
        audio_q.put(None)

        partials: list[str] = []
        result = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000)

        parsed = urllib.parse.urlsplit(captured["url"])
        assert parsed.scheme == "ws"
        assert parsed.netloc == "localhost:8080"
        assert parsed.path == "/v1/listen"
        qs = urllib.parse.parse_qs(parsed.query)
        assert qs["model"] == ["nova-3"]
        assert qs["encoding"] == ["linear16"]
        assert qs["sample_rate"] == ["16000"]
        assert qs["channels"] == ["1"]
        assert qs["interim_results"] == ["true"]
        assert qs["keyterm"] == ["Deepgram"]
        assert ("Authorization", "Token test-dg-stream") in captured["headers"]

        assert any(json.loads(t) == {"type": "CloseStream"} for t in mock_ws.sent_text)
        assert partials == [
            "hello",
            "Hello world.",
            "Hello world. How are",
            "Hello world. How are you?",
        ]
        assert result.text == "Hello world. How are you?"
        assert result.provider == "deepgram"

    def test_stream_cancel_and_error_handling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = DeepgramProvider(DeepgramASRConfig(enabled=True, api_key="test-dg"))

        # Cancel mid-stream
        cancel_ws = _ScriptedWS()
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: cancel_ws)
        cancel_ev = threading.Event()
        q_cancel: queue.Queue[bytes | None] = queue.Queue()

        def stop_soon() -> None:
            time.sleep(0.05)
            cancel_ev.set()

        t = threading.Thread(target=stop_soon, daemon=True)
        t.start()
        res = provider.stream_transcribe(q_cancel, lambda _: None, cancel_event=cancel_ev)
        t.join(1.0)
        assert res.text == ""
        assert cancel_ws.closed is True

        # Server error message raises RuntimeError
        def on_send_err(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "binary":
                ws.push_json({"type": "Error", "description": "invalid audio format"})

        err_ws = _ScriptedWS(on_send=on_send_err)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: err_ws)
        q_err: queue.Queue[bytes | None] = queue.Queue()
        q_err.put(b"\x01\x02" * 1600)
        q_err.put(None)
        with pytest.raises(RuntimeError, match="invalid audio format"):
            provider.stream_transcribe(q_err, lambda _: None)

        # Premature disconnect before EOF raises
        drop_ws = _ScriptedWS()
        drop_ws.push_error(ConnectionError("websocket closed by server"))
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: drop_ws)
        q_drop: queue.Queue[bytes | None] = queue.Queue()
        with pytest.raises(ConnectionError, match="websocket closed"):
            provider.stream_transcribe(q_drop, lambda _: None)

    def test_stream_keepalive_during_silence_and_stops_on_eof(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(deepgram_mod, "KEEPALIVE_INTERVAL_SECONDS", 0.04)

        def on_send(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "text" and json.loads(payload).get("type") == "CloseStream":
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": True,
                        "channel": {"alternatives": [{"transcript": "after silence"}]},
                    }
                )
                ws.push_json({"type": "Metadata", "request_id": "req-ka"})

        mock_ws = _ScriptedWS(on_send=on_send)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: mock_ws)

        provider = DeepgramProvider(DeepgramASRConfig(enabled=True, api_key="test-dg"))
        audio_q: queue.Queue[bytes | None] = queue.Queue()

        def feeder() -> None:
            time.sleep(0.14)
            audio_q.put(b"\x01\x02" * 1600)
            audio_q.put(None)

        t = threading.Thread(target=feeder, daemon=True)
        t.start()
        res = provider.stream_transcribe(audio_q, lambda _: None, timeout=2.0)
        t.join(1.0)

        sent_types = [json.loads(msg)["type"] for msg in mock_ws.sent_text]
        assert sent_types.count("KeepAlive") >= 2
        assert sent_types[-1] == "CloseStream"
        assert res.text == "after silence"

    def test_unconfirmed_close_stream_timeout_and_disconnect_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Case 1: Server hangs after CloseStream without Metadata -> TimeoutError
        def on_send_no_confirm(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "binary":
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "partial only"}]},
                    }
                )

        hang_ws = _ScriptedWS(on_send=on_send_no_confirm)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: hang_ws)

        provider = DeepgramProvider(DeepgramASRConfig(enabled=True, api_key="test-dg"))
        q: queue.Queue[bytes | None] = queue.Queue()
        q.put(b"\x01\x02" * 1600)
        q.put(None)

        with pytest.raises(TimeoutError, match="CloseStream"):
            provider.stream_transcribe(q, lambda _: None, timeout=0.15)
        assert hang_ws.closed is True

        # Case 2: Interim transcript followed by TCP reset (ConnectionError) after
        # CloseStream without Metadata must raise instead of returning partial text
        def on_send_reset(ws: _ScriptedWS, kind: str, payload: Any) -> None:
            if kind == "binary":
                ws.push_json(
                    {
                        "type": "Results",
                        "is_final": False,
                        "channel": {"alternatives": [{"transcript": "interim only"}]},
                    }
                )
            elif kind == "text" and json.loads(payload).get("type") == "CloseStream":
                ws.push_error(ConnectionError("websocket closed by server"))

        reset_ws = _ScriptedWS(on_send=on_send_reset)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: reset_ws)
        q_reset: queue.Queue[bytes | None] = queue.Queue()
        q_reset.put(b"\x01\x02" * 1600)
        q_reset.put(None)

        with pytest.raises(ConnectionError, match="websocket closed"):
            provider.stream_transcribe(q_reset, lambda _: None, timeout=1.0)
        assert reset_ws.closed is True


# ------------------------------------------------------------------ Volcengine


class TestVolcengineASRProvider:
    def test_metadata_and_availability(self) -> None:
        p_disabled = VolcengineASRProvider(
            VolcengineASRConfig(enabled=False, app_id="app1", access_token="tok1")
        )
        assert p_disabled.name == "volcengine_asr"
        assert p_disabled.label == "火山引擎豆包 ASR (官方流式)"
        assert p_disabled.kind == "remote"
        assert p_disabled.supports_streaming is True
        ok, reason = p_disabled.is_available()
        assert ok is False
        assert reason and "Disabled" in reason

        p_no_app = VolcengineASRProvider(
            VolcengineASRConfig(enabled=True, app_id="", access_token="tok1")
        )
        ok, reason = p_no_app.is_available()
        assert ok is False
        assert reason and "app_id" in reason

        p_no_tok = VolcengineASRProvider(
            VolcengineASRConfig(enabled=True, app_id="app1", access_token="")
        )
        ok, reason = p_no_tok.is_available()
        assert ok is False
        assert reason and "access_token" in reason

        p_ready = VolcengineASRProvider(
            VolcengineASRConfig(enabled=True, app_id="app1", access_token="tok1")
        )
        assert p_ready.is_available() == (True, None)

    def test_binary_protocol_encoding_and_decoding(self) -> None:
        # Full client request encoding
        init_frame = build_full_client_request(uid="uid-1", sample_rate=16000, language="zh-CN")
        assert init_frame[:4] == bytes([0x11, 0x10, 0x11, 0x00])
        payload_len = struct.unpack(">I", init_frame[4:8])[0]
        assert payload_len == len(init_frame) - 8
        payload_json = json.loads(gzip.decompress(init_frame[8:]).decode("utf-8"))
        assert payload_json["user"]["uid"] == "uid-1"
        assert payload_json["audio"] == {
            "format": "pcm",
            "codec": "raw",
            "rate": 16000,
            "bits": 16,
            "channel": 1,
            "language": "zh-CN",
        }
        assert payload_json["request"]["model_name"] == "bigmodel"
        assert payload_json["request"]["result_type"] == "full"

        # Audio frame encoding (normal vs last, compressed vs raw)
        pcm = b"\x01\x02\x03\x04" * 100
        normal_frame = build_audio_frame(pcm, is_last=False, compress=True)
        assert normal_frame[0] == 0x11
        assert (normal_frame[1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST
        assert (normal_frame[1] & 0x0F) == FLAG_NO_SEQUENCE
        assert normal_frame[2] == 0x01
        assert gzip.decompress(normal_frame[8:]) == pcm

        last_raw_frame = build_audio_frame(b"\xaa\xbb", is_last=True, compress=False)
        assert (last_raw_frame[1] & 0x0F) == FLAG_NEG_SEQUENCE
        assert last_raw_frame[2] == 0x00
        assert last_raw_frame[8:] == b"\xaa\xbb"

        # Server full response decoding (gzip + positive sequence)
        resp_gzip = _make_volc_response_frame(
            {"result": {"text": "你好火山"}},
            flags=FLAG_POS_SEQUENCE,
            sequence=2,
            compress=True,
        )
        parsed = parse_server_response(resp_gzip)
        assert parsed.msg_type == MSG_TYPE_FULL_SERVER_RESPONSE
        assert parsed.sequence == 2
        assert parsed.is_last is False
        assert parsed.is_error is False
        assert parsed.text == "你好火山"

        # Server full response decoding (plain JSON + last negative sequence)
        resp_final = _make_volc_response_frame(
            {"result": {"text": "你好火山引擎。"}},
            flags=FLAG_NEG_WITH_SEQUENCE,
            sequence=-3,
            compress=False,
        )
        parsed_final = parse_server_response(resp_final)
        assert parsed_final.is_last is True
        assert parsed_final.sequence == -3
        assert parsed_final.text == "你好火山引擎。"

        # Server error frame decoding
        err_frame = _make_volc_error_frame(45000001, {"message": "invalid auth"}, compress=True)
        parsed_err = parse_server_response(err_frame)
        assert parsed_err.is_error is True
        assert parsed_err.error_code == 45000001
        assert parsed_err.error_message == "invalid auth"

        # Truncated frame raises ValueError
        with pytest.raises(ValueError, match="too short"):
            parse_server_response(b"\x11\x90")

    def test_batch_and_stream_transcribe_with_mock_ws(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        def on_send(ws: _ScriptedWS, kind: str, payload: bytes) -> None:
            assert kind == "binary"
            msg_type = (payload[1] >> 4) & 0x0F
            flags = payload[1] & 0x0F
            if msg_type == MSG_TYPE_AUDIO_ONLY_REQUEST:
                if flags & FLAG_NEG_SEQUENCE:
                    ws.push_bytes(
                        _make_volc_response_frame(
                            {"result": {"text": "你好，火山引擎。"}},
                            flags=FLAG_NEG_WITH_SEQUENCE,
                            sequence=-2,
                            compress=True,
                        )
                    )
                else:
                    ws.push_bytes(
                        _make_volc_response_frame(
                            {"result": {"text": "你好"}},
                            flags=FLAG_POS_SEQUENCE,
                            sequence=1,
                            compress=True,
                        )
                    )

        mock_ws = _ScriptedWS(on_send=on_send)

        def fake_connect(url: str, headers: Any = (), timeout: float = 10.0) -> _ScriptedWS:
            captured["url"] = url
            captured["headers"] = dict(headers)
            return mock_ws

        monkeypatch.setattr(common, "ws_connect", fake_connect)

        cfg = VolcengineASRConfig(
            enabled=True,
            app_id="test-app-id",
            access_token="test-access-token",
            resource_id="volc.bigasr.sauc.duration",
            base_url="wss://openspeech.bytedance.com/api/v3/sauc/bigmodel",
            language="zh-CN",
        )
        provider = VolcengineASRProvider(cfg)

        # Streaming test
        audio_q: queue.Queue[bytes | None] = queue.Queue()
        audio_q.put(b"\x01\x02" * 3200)  # 6400 bytes -> normal audio frame
        audio_q.put(b"\x03\x04" * 800)   # 1600 bytes -> flushed as last audio frame on EOF
        audio_q.put(None)

        partials: list[str] = []
        stream_res = provider.stream_transcribe(audio_q, partials.append, sample_rate=16000)

        assert captured["url"] == "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel"
        assert captured["headers"]["X-Api-App-Key"] == "test-app-id"
        assert captured["headers"]["X-Api-Access-Key"] == "test-access-token"
        assert captured["headers"]["X-Api-Resource-Id"] == "volc.bigasr.sauc.duration"
        assert captured["headers"]["X-Api-Connect-Id"]

        # Frame 0 is full client request, frame 1 is normal audio, frame 2 is last audio
        assert len(mock_ws.sent_binary) == 3
        assert (mock_ws.sent_binary[0][1] >> 4) == MSG_TYPE_FULL_CLIENT_REQUEST
        assert (mock_ws.sent_binary[1][1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST
        assert (mock_ws.sent_binary[1][1] & 0x0F) == FLAG_NO_SEQUENCE
        assert (mock_ws.sent_binary[2][1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST
        assert (mock_ws.sent_binary[2][1] & 0x0F) == FLAG_NEG_SEQUENCE
        assert partials == ["你好", "你好，火山引擎。"]
        assert stream_res.text == "你好，火山引擎。"
        assert stream_res.provider == "volcengine_asr"

        # Batch transcribe test
        batch_ws = _ScriptedWS(on_send=on_send)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: batch_ws)
        batch_res = provider.transcribe(b"\x05\x06" * 4000, sample_rate=16000)
        assert batch_res.text == "你好，火山引擎。"
        assert batch_res.provider == "volcengine_asr"
        assert provider.transcribe(b"").text == ""

    def test_cancel_and_error_frame_handling(self, monkeypatch: pytest.MonkeyPatch) -> None:
        provider = VolcengineASRProvider(
            VolcengineASRConfig(enabled=True, app_id="test-app", access_token="test-tok")
        )

        # Mid-stream cancel closes WS
        cancel_ws = _ScriptedWS()
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: cancel_ws)
        cancel_ev = threading.Event()
        q_cancel: queue.Queue[bytes | None] = queue.Queue()

        def trigger_cancel() -> None:
            time.sleep(0.05)
            cancel_ev.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        res = provider.stream_transcribe(q_cancel, lambda _: None, cancel_event=cancel_ev)
        t.join(1.0)
        assert res.text == ""
        assert cancel_ws.closed is True

        # Server error frame raises RuntimeError
        def on_send_err(ws: _ScriptedWS, kind: str, payload: bytes) -> None:
            if (payload[1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST:
                ws.push_bytes(_make_volc_error_frame(45000010, "quota exceeded"))

        err_ws = _ScriptedWS(on_send=on_send_err)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: err_ws)
        q_err: queue.Queue[bytes | None] = queue.Queue()
        q_err.put(b"\x01\x02" * 3200)
        q_err.put(None)
        with pytest.raises(RuntimeError, match="45000010.*quota exceeded"):
            provider.stream_transcribe(q_err, lambda _: None)

    def test_unconfirmed_eof_timeout_and_premature_disconnect_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = VolcengineASRProvider(
            VolcengineASRConfig(enabled=True, app_id="test-app", access_token="test-tok")
        )

        # Case 1: Server sends non-final response and hangs after EOF -> TimeoutError
        def on_send_hang(ws: _ScriptedWS, kind: str, payload: bytes) -> None:
            if (payload[1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST and (payload[1] & FLAG_NEG_SEQUENCE):
                ws.push_bytes(
                    _make_volc_response_frame(
                        {"result": {"text": "半截结果"}},
                        flags=FLAG_POS_SEQUENCE,
                        sequence=1,
                        compress=True,
                    )
                )

        hang_ws = _ScriptedWS(on_send=on_send_hang)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: hang_ws)
        q_hang: queue.Queue[bytes | None] = queue.Queue()
        q_hang.put(b"\x01\x02" * 3200)
        q_hang.put(None)
        with pytest.raises(TimeoutError, match="final server response"):
            provider.stream_transcribe(q_hang, lambda _: None, timeout=0.15)
        assert hang_ws.closed is True

        # Case 2: Server disconnects after EOF WITHOUT frame.is_last -> raises ConnectionError
        def on_send_drop(ws: _ScriptedWS, kind: str, payload: bytes) -> None:
            if (payload[1] >> 4) == MSG_TYPE_AUDIO_ONLY_REQUEST and (payload[1] & FLAG_NEG_SEQUENCE):
                ws.push_bytes(
                    _make_volc_response_frame(
                        {"result": {"text": "未确认结果"}},
                        flags=FLAG_POS_SEQUENCE,
                        sequence=1,
                        compress=True,
                    )
                )
                ws.push_error(ConnectionError("websocket closed by server"))

        drop_ws = _ScriptedWS(on_send=on_send_drop)
        monkeypatch.setattr(common, "ws_connect", lambda *a, **kw: drop_ws)
        q_drop: queue.Queue[bytes | None] = queue.Queue()
        q_drop.put(b"\x01\x02" * 3200)
        q_drop.put(None)
        with pytest.raises(ConnectionError, match="websocket closed"):
            provider.stream_transcribe(q_drop, lambda _: None, timeout=1.0)
