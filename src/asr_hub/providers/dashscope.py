"""Alibaba Cloud DashScope official real-time WebSocket streaming ASR provider."""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable
from typing import Any

from asr_hub.config import DashScopeASRConfig
from asr_hub.providers import _common as common
from asr_hub.providers.base import ASRResult, BaseASRProvider

DEFAULT_DASHSCOPE_WS_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
CHUNK_BYTES = 3200  # 100 ms of 16kHz 16-bit mono PCM


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF


def _join_segments(finalized: list[str], interim: str = "") -> str:
    parts = [seg.strip() for seg in finalized if seg.strip()]
    if interim.strip():
        parts.append(interim.strip())
    out = ""
    for part in parts:
        if out:
            last_ch = out[-1]
            first_ch = part[0]
            if (
                not last_ch.isspace()
                and not _is_cjk(last_ch)
                and not _is_cjk(first_ch)
                and first_ch not in ",.!?;:)]}，。！？；：、"
            ):
                out += " "
        out += part
    return out


def _normalize_ws_url(base_url: str) -> str:
    raw = (base_url or DEFAULT_DASHSCOPE_WS_URL).strip()
    if not raw:
        return DEFAULT_DASHSCOPE_WS_URL
    parts = urllib.parse.urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme == "https":
        scheme = "wss"
    elif scheme == "http":
        scheme = "ws"
    elif not scheme:
        return DEFAULT_DASHSCOPE_WS_URL
    return urllib.parse.urlunsplit((scheme, parts.netloc, parts.path, parts.query, parts.fragment))


def build_run_task_message(
    task_id: str,
    *,
    model: str,
    sample_rate: int = 16000,
    vocabulary_id: str = "",
    language_hints: list[str] | None = None,
) -> dict[str, Any]:
    """Build a DashScope real-time ASR ``run-task`` command payload."""
    parameters: dict[str, Any] = {
        "format": "pcm",
        "sample_rate": int(sample_rate),
    }
    vocab = (vocabulary_id or "").strip()
    if vocab:
        parameters["vocabulary_id"] = vocab
    hints = [str(item).strip() for item in (language_hints or []) if str(item).strip()]
    if hints:
        parameters["language_hints"] = hints

    return {
        "header": {
            "action": "run-task",
            "task_id": task_id,
            "streaming": "duplex",
        },
        "payload": {
            "task_group": "audio",
            "task": "asr",
            "function": "recognition",
            "model": (model or "paraformer-realtime-v2").strip(),
            "parameters": parameters,
            "input": {},
        },
    }


def build_finish_task_message(task_id: str) -> dict[str, Any]:
    """Build a DashScope real-time ASR ``finish-task`` command payload."""
    return {
        "header": {
            "action": "finish-task",
            "task_id": task_id,
            "streaming": "duplex",
        },
        "payload": {
            "input": {},
        },
    }


def _extract_sentence(payload: dict[str, Any]) -> tuple[str | None, bool]:
    """Extract ``(text, is_final)`` from a DashScope result payload."""
    output = payload.get("output")
    if not isinstance(output, dict):
        return None, False

    sentence = output.get("sentence")
    if isinstance(sentence, dict):
        if sentence.get("heartbeat"):
            return None, False
        text = sentence.get("text")
        if not isinstance(text, str):
            return None, False
        sentence_end = sentence.get("sentence_end")
        if isinstance(sentence_end, bool):
            is_final = sentence_end
        else:
            is_final = sentence.get("end_time") is not None
        return text, is_final

    fallback_text = output.get("text")
    if isinstance(fallback_text, str):
        return fallback_text, True

    return None, False


class DashScopeProvider(BaseASRProvider):
    """Official Alibaba Cloud DashScope real-time streaming ASR provider."""

    name = "dashscope"
    label = "阿里云百炼 DashScope (流式)"
    description = "Alibaba Cloud DashScope real-time WebSocket ASR (Paraformer / Fun-ASR)"
    kind = "remote"
    requires_opus = False
    supports_streaming = True
    install_hint: str | None = None

    def __init__(self, config: DashScopeASRConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Disabled in config (enable dashscope_asr and set api_key)"
        if not (self.config.api_key or "").strip():
            return False, "Missing dashscope_asr.api_key"
        return True, None

    def _effective_timeout(self, timeout: float) -> float:
        cfg_timeout = getattr(self.config, "timeout_seconds", 45.0)
        if isinstance(cfg_timeout, (int, float)) and cfg_timeout > 0:
            return min(float(timeout), float(cfg_timeout))
        return float(timeout)

    def _ws_headers(self) -> list[tuple[str, str]]:
        return [("Authorization", f"bearer {self.config.api_key.strip()}")]

    def _run_session(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None] | None,
        *,
        sample_rate: int,
        timeout: float,
        cancel_event: threading.Event | None,
        measure_from_start: bool,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "DashScope ASR provider is not configured")

        cancel = cancel_event or threading.Event()
        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        t0 = time.monotonic()
        finish_t0: float | None = None
        eff_timeout = self._effective_timeout(timeout)
        url = _normalize_ws_url(self.config.base_url)
        task_id = uuid.uuid4().hex
        ws = common.ws_connect(url, self._ws_headers(), timeout=min(10.0, eff_timeout))

        finalized_segments: list[str] = []
        current_partial = [""]
        latest_text = [""]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        started = threading.Event()
        done = threading.Event()
        stop = threading.Event()
        finish_sent = threading.Event()
        server_confirmed = threading.Event()

        def handle_message(raw: bytes) -> None:
            try:
                obj = json.loads(raw.decode("utf-8", "replace"))
            except (ValueError, UnicodeError):
                return
            if not isinstance(obj, dict):
                return

            header = obj.get("header")
            if not isinstance(header, dict):
                header = {}
            payload = obj.get("payload")
            if not isinstance(payload, dict):
                payload = {}

            event = str(header.get("event") or "").strip().lower()
            if event == "task-started":
                started.set()
                return

            if event == "task-failed":
                code = header.get("error_code") or header.get("status_code") or ""
                msg = (
                    header.get("error_message")
                    or header.get("message")
                    or payload.get("message")
                    or "task failed"
                )
                detail = f"DashScope ASR error ({code}): {msg}" if code else f"DashScope ASR error: {msg}"
                error[0] = RuntimeError(detail)
                started.set()
                done.set()
                return

            if event in ("result-generated", "task-finished"):
                text, is_final = _extract_sentence(payload)
                if text is not None:
                    cleaned_seg = text.strip()
                    if is_final:
                        if cleaned_seg:
                            finalized_segments.append(cleaned_seg)
                        current_partial[0] = ""
                    else:
                        current_partial[0] = cleaned_seg
                    combined = _join_segments(finalized_segments, current_partial[0])
                    latest_text[0] = combined
                    if (
                        on_partial is not None
                        and combined
                        and combined != last_emitted[0]
                        and not cancel.is_set()
                    ):
                        last_emitted[0] = combined
                        try:
                            on_partial(combined)
                        except Exception:
                            pass
                if event == "task-finished":
                    server_confirmed.set()
                    done.set()
                return

        def read_loop() -> None:
            while not stop.is_set():
                try:
                    raw = ws.recv(0.5)
                except TimeoutError:
                    continue
                except Exception as exc:
                    if not stop.is_set() and not done.is_set():
                        error[0] = exc
                    started.set()
                    done.set()
                    return
                handle_message(raw)
                if done.is_set():
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        eof = False
        has_audio = False
        try:
            run_msg = build_run_task_message(
                task_id,
                model=self.config.model,
                sample_rate=sample_rate,
                vocabulary_id=self.config.vocabulary_id,
                language_hints=self.config.language_hints,
            )
            ws.send_text(json.dumps(run_msg, ensure_ascii=False, separators=(",", ":")))
            reader.start()

            start_deadline = time.monotonic() + min(10.0, eff_timeout)
            while not started.is_set() and not done.is_set() and not cancel.is_set():
                remain = start_deadline - time.monotonic()
                if remain <= 0:
                    raise TimeoutError("DashScope ASR timed out waiting for task-started")
                started.wait(min(0.1, remain))

            if cancel.is_set():
                return ASRResult(text="", provider=self.name, latency_ms=0)
            if error[0] is not None:
                raise error[0]
            if done.is_set():
                raise RuntimeError("DashScope ASR session ended before task-started")

            buf = bytearray()
            while not done.is_set() and not cancel.is_set():
                try:
                    item = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    eof = True
                    finish_t0 = time.monotonic()
                    break
                if not item:
                    continue
                has_audio = True
                buf.extend(item)
                while len(buf) >= CHUNK_BYTES and not done.is_set() and not cancel.is_set():
                    chunk = bytes(buf[:CHUNK_BYTES])
                    del buf[:CHUNK_BYTES]
                    ws.send_binary(chunk)

            if eof and has_audio and not done.is_set() and not cancel.is_set():
                while buf and not done.is_set() and not cancel.is_set():
                    chunk = bytes(buf[:CHUNK_BYTES])
                    del buf[:CHUNK_BYTES]
                    ws.send_binary(chunk)
                if not done.is_set() and not cancel.is_set():
                    finish_sent.set()
                    finish_msg = build_finish_task_message(task_id)
                    ws.send_text(json.dumps(finish_msg, ensure_ascii=False, separators=(",", ":")))
                    wait_deadline = (
                        t0 + eff_timeout if measure_from_start else time.monotonic() + eff_timeout
                    )
                    while not done.is_set() and not cancel.is_set():
                        remain = wait_deadline - time.monotonic()
                        if remain <= 0:
                            break
                        done.wait(min(0.1, remain))
        except Exception:
            if cancel.is_set():
                return ASRResult(text="", provider=self.name, latency_ms=0)
            raise
        finally:
            stop.set()
            ws.close()
            if reader.is_alive():
                reader.join(2.0)

        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        if error[0] is not None:
            raise error[0]

        if not eof:
            raise RuntimeError(f"{self.name} stream ended before EOF")

        if has_audio:
            if not finish_sent.is_set():
                raise RuntimeError(f"{self.name} stream ended before finish-task was sent")
            if not server_confirmed.is_set():
                if done.is_set():
                    raise RuntimeError(
                        f"{self.name} stream closed before task-finished confirmation"
                    )
                raise TimeoutError(
                    f"{self.name} timed out waiting for task-finished after EOF"
                )

        final_text = latest_text[0].strip()
        ref_t0 = t0 if measure_from_start else (finish_t0 if finish_t0 is not None else t0)
        latency_ms = int((time.monotonic() - ref_t0) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "DashScope ASR provider is not configured")
        if not pcm_bytes:
            return ASRResult(text="", provider=self.name, latency_ms=0)

        audio_q: queue.Queue[bytes | None] = queue.Queue()
        for offset in range(0, len(pcm_bytes), CHUNK_BYTES):
            audio_q.put(pcm_bytes[offset : offset + CHUNK_BYTES])
        audio_q.put(None)
        return self._run_session(
            audio_q,
            on_partial=None,
            sample_rate=sample_rate,
            timeout=timeout,
            cancel_event=None,
            measure_from_start=True,
        )

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        return self._run_session(
            audio_queue,
            on_partial=on_partial,
            sample_rate=sample_rate,
            timeout=timeout,
            cancel_event=cancel_event,
            measure_from_start=False,
        )
