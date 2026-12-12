"""Volcengine BigModel SAUC v3 official streaming ASR provider (binary WebSocket)."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import queue
import struct
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable
from typing import Any

from asr_hub.config import VolcengineASRConfig
from asr_hub.providers import _common as common
from asr_hub.providers.base import ASRResult, BaseASRProvider

DEFAULT_VOLCENGINE_WS_URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel"
DEFAULT_VOLCENGINE_RESOURCE_ID = "volc.bigasr.sauc.duration"
CHUNK_BYTES = 6400  # 200 ms of 16kHz 16-bit mono PCM

# Volcengine SAUC v3 binary protocol constants
PROTOCOL_VERSION = 0x1
HEADER_SIZE_UNITS = 0x1  # 1 * 4 bytes = 4 bytes

MSG_TYPE_FULL_CLIENT_REQUEST = 0x1
MSG_TYPE_AUDIO_ONLY_REQUEST = 0x2
MSG_TYPE_FULL_SERVER_RESPONSE = 0x9
MSG_TYPE_SERVER_ACK = 0xB
MSG_TYPE_SERVER_ERROR = 0xF

FLAG_NO_SEQUENCE = 0x0
FLAG_POS_SEQUENCE = 0x1
FLAG_NEG_SEQUENCE = 0x2
FLAG_NEG_WITH_SEQUENCE = 0x3

SERIAL_NONE = 0x0
SERIAL_JSON = 0x1

COMPRESS_NONE = 0x0
COMPRESS_GZIP = 0x1


@dataclass(slots=True)
class VolcengineServerFrame:
    """Decoded Volcengine SAUC v3 server WebSocket binary frame."""

    msg_type: int
    is_last: bool = False
    sequence: int | None = None
    text: str | None = None
    payload: dict[str, Any] | None = None
    is_error: bool = False
    error_code: int = 0
    error_message: str = ""


def _normalize_ws_url(base_url: str) -> str:
    raw = (base_url or DEFAULT_VOLCENGINE_WS_URL).strip()
    if not raw:
        return DEFAULT_VOLCENGINE_WS_URL
    parts = urllib.parse.urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme == "https":
        scheme = "wss"
    elif scheme == "http":
        scheme = "ws"
    elif not scheme:
        return DEFAULT_VOLCENGINE_WS_URL
    return urllib.parse.urlunsplit((scheme, parts.netloc, parts.path, parts.query, parts.fragment))


def build_header(
    msg_type: int,
    flags: int,
    serialization: int,
    compression: int,
) -> bytes:
    """Build the 4-byte Volcengine SAUC v3 binary frame header."""
    return bytes(
        [
            ((PROTOCOL_VERSION & 0x0F) << 4) | (HEADER_SIZE_UNITS & 0x0F),
            ((msg_type & 0x0F) << 4) | (flags & 0x0F),
            ((serialization & 0x0F) << 4) | (compression & 0x0F),
            0x00,
        ]
    )


def build_full_client_request(
    *,
    uid: str,
    sample_rate: int = 16000,
    language: str = "",
    compress: bool = True,
) -> bytes:
    """Encode the initial full-client-request binary frame (4-byte header + gzip JSON)."""
    audio_cfg: dict[str, Any] = {
        "format": "pcm",
        "codec": "raw",
        "rate": int(sample_rate),
        "bits": 16,
        "channel": 1,
    }
    lang = (language or "").strip()
    if lang:
        audio_cfg["language"] = lang

    payload_obj: dict[str, Any] = {
        "user": {"uid": uid},
        "audio": audio_cfg,
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "enable_ddc": False,
            "show_utterances": True,
            "result_type": "full",
        },
    }
    raw_json = json.dumps(payload_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    body = gzip.compress(raw_json) if compress else raw_json
    header = build_header(
        MSG_TYPE_FULL_CLIENT_REQUEST,
        FLAG_NO_SEQUENCE,
        SERIAL_JSON,
        COMPRESS_GZIP if compress else COMPRESS_NONE,
    )
    return header + struct.pack(">I", len(body)) + body


def build_audio_frame(
    pcm_chunk: bytes,
    *,
    is_last: bool = False,
    compress: bool = True,
) -> bytes:
    """Encode an audio-only client request binary frame."""
    flags = FLAG_NEG_SEQUENCE if is_last else FLAG_NO_SEQUENCE
    body = gzip.compress(pcm_chunk) if compress else pcm_chunk
    header = build_header(
        MSG_TYPE_AUDIO_ONLY_REQUEST,
        flags,
        SERIAL_NONE,
        COMPRESS_GZIP if compress else COMPRESS_NONE,
    )
    return header + struct.pack(">I", len(body)) + body


def _extract_result_text(obj: dict[str, Any]) -> str | None:
    result = obj.get("result")
    if isinstance(result, dict):
        text = result.get("text")
        if isinstance(text, str):
            return text
    elif isinstance(result, list) and result:
        first = result[0]
        if isinstance(first, dict) and isinstance(first.get("text"), str):
            return first["text"]
    return None


def parse_server_response(data: bytes) -> VolcengineServerFrame:
    """Parse a Volcengine SAUC v3 binary server frame (full response or error frame)."""
    if len(data) < 4:
        raise ValueError("Volcengine SAUC frame too short (< 4 bytes)")

    header_size = (data[0] & 0x0F) * 4
    if header_size < 4 or len(data) < header_size:
        raise ValueError(f"Invalid Volcengine SAUC header size: {header_size}")

    msg_type = (data[1] >> 4) & 0x0F
    msg_flags = data[1] & 0x0F
    serialization = (data[2] >> 4) & 0x0F
    compression = data[2] & 0x0F
    offset = header_size

    if msg_type == MSG_TYPE_SERVER_ERROR:
        if len(data) < offset + 8:
            raise ValueError("Volcengine SAUC error frame truncated")
        error_code, msg_size = struct.unpack(">II", data[offset : offset + 8])
        offset += 8
        raw_err = data[offset : offset + msg_size]
        if compression == COMPRESS_GZIP and raw_err:
            try:
                raw_err = gzip.decompress(raw_err)
            except OSError:
                pass
        err_text = raw_err.decode("utf-8", "replace").strip()
        if err_text:
            try:
                parsed_err = json.loads(err_text)
                if isinstance(parsed_err, dict):
                    err_text = str(
                        parsed_err.get("message")
                        or parsed_err.get("error")
                        or parsed_err.get("msg")
                        or err_text
                    )
            except ValueError:
                pass
        return VolcengineServerFrame(
            msg_type=msg_type,
            is_last=True,
            is_error=True,
            error_code=error_code,
            error_message=err_text or "server error",
        )

    if msg_type == MSG_TYPE_FULL_SERVER_RESPONSE:
        sequence: int | None = None
        if msg_flags & FLAG_POS_SEQUENCE:
            if len(data) < offset + 4:
                raise ValueError("Volcengine SAUC response missing sequence field")
            sequence = struct.unpack(">i", data[offset : offset + 4])[0]
            offset += 4

        is_last = bool(msg_flags & FLAG_NEG_SEQUENCE) or (sequence is not None and sequence < 0)

        if len(data) < offset + 4:
            raise ValueError("Volcengine SAUC response missing payload size")
        payload_size = struct.unpack(">I", data[offset : offset + 4])[0]
        offset += 4
        if len(data) < offset + payload_size:
            raise ValueError("Volcengine SAUC response payload truncated")
        payload_bytes = data[offset : offset + payload_size]

        if compression == COMPRESS_GZIP and payload_bytes:
            payload_bytes = gzip.decompress(payload_bytes)

        payload_obj: dict[str, Any] | None = None
        text: str | None = None
        if serialization == SERIAL_JSON and payload_bytes:
            decoded = json.loads(payload_bytes.decode("utf-8", "replace"))
            if isinstance(decoded, dict):
                payload_obj = decoded
                text = _extract_result_text(decoded)
                if decoded.get("error") and text is None:
                    return VolcengineServerFrame(
                        msg_type=msg_type,
                        is_last=True,
                        sequence=sequence,
                        payload=payload_obj,
                        is_error=True,
                        error_code=int(decoded.get("code") or 0),
                        error_message=str(decoded.get("error")),
                    )

        return VolcengineServerFrame(
            msg_type=msg_type,
            is_last=is_last,
            sequence=sequence,
            text=text,
            payload=payload_obj,
        )

    return VolcengineServerFrame(msg_type=msg_type, is_last=bool(msg_flags & FLAG_NEG_SEQUENCE))


class VolcengineASRProvider(BaseASRProvider):
    """Volcengine BigModel SAUC v3 official streaming ASR provider."""

    name = "volcengine_asr"
    label = "火山引擎豆包 ASR (官方流式)"
    description = "Volcengine BigModel SAUC v3 official streaming ASR (binary WebSocket)"
    kind = "remote"
    requires_opus = False
    supports_streaming = True
    install_hint: str | None = None

    def __init__(self, config: VolcengineASRConfig) -> None:
        self.config = config

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return (
                False,
                "Disabled in config (enable volcengine_asr and set app_id & access_token)",
            )
        if not (self.config.app_id or "").strip():
            return False, "Missing volcengine_asr.app_id"
        if not (self.config.access_token or "").strip():
            return False, "Missing volcengine_asr.access_token"
        return True, None

    def _effective_timeout(self, timeout: float) -> float:
        cfg_timeout = getattr(self.config, "timeout_seconds", 45.0)
        if isinstance(cfg_timeout, (int, float)) and cfg_timeout > 0:
            return min(float(timeout), float(cfg_timeout))
        return float(timeout)

    def _ws_headers(self, connect_id: str) -> list[tuple[str, str]]:
        resource_id = (self.config.resource_id or DEFAULT_VOLCENGINE_RESOURCE_ID).strip()
        return [
            ("X-Api-App-Key", self.config.app_id.strip()),
            ("X-Api-Access-Key", self.config.access_token.strip()),
            ("X-Api-Resource-Id", resource_id or DEFAULT_VOLCENGINE_RESOURCE_ID),
            ("X-Api-Connect-Id", connect_id),
        ]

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
            raise RuntimeError(reason or "Volcengine ASR provider is not configured")

        cancel = cancel_event or threading.Event()
        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        t0 = time.monotonic()
        finish_t0: float | None = None
        eff_timeout = self._effective_timeout(timeout)
        url = _normalize_ws_url(self.config.base_url)
        connect_id = str(uuid.uuid4())
        ws = common.ws_connect(url, self._ws_headers(connect_id), timeout=min(10.0, eff_timeout))

        latest_text = [""]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()
        eof_sent = threading.Event()
        server_confirmed = threading.Event()

        def read_loop() -> None:
            while not stop.is_set():
                try:
                    raw = ws.recv(0.5)
                except TimeoutError:
                    continue
                except Exception as exc:
                    if not stop.is_set() and not done.is_set():
                        error[0] = exc
                    done.set()
                    return

                try:
                    frame = parse_server_response(raw)
                except Exception as exc:
                    if not stop.is_set():
                        error[0] = RuntimeError(f"Volcengine ASR invalid frame: {exc}")
                    done.set()
                    return

                if frame.is_error:
                    error[0] = RuntimeError(
                        f"Volcengine ASR error {frame.error_code}: {frame.error_message}"
                    )
                    done.set()
                    return

                if frame.text is not None:
                    cleaned = frame.text.strip()
                    if cleaned:
                        latest_text[0] = cleaned
                        if (
                            on_partial is not None
                            and cleaned != last_emitted[0]
                            and not cancel.is_set()
                        ):
                            last_emitted[0] = cleaned
                            try:
                                on_partial(cleaned)
                            except Exception:
                                pass

                if frame.is_last:
                    server_confirmed.set()
                    done.set()
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        eof = False
        has_audio = False
        try:
            init_frame = build_full_client_request(
                uid=connect_id,
                sample_rate=sample_rate,
                language=self.config.language,
            )
            ws.send_binary(init_frame)
            reader.start()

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
                    ws.send_binary(build_audio_frame(chunk, is_last=False))

            if eof and has_audio and not done.is_set() and not cancel.is_set():
                while len(buf) > CHUNK_BYTES and not done.is_set() and not cancel.is_set():
                    chunk = bytes(buf[:CHUNK_BYTES])
                    del buf[:CHUNK_BYTES]
                    ws.send_binary(build_audio_frame(chunk, is_last=False))
                if not done.is_set() and not cancel.is_set():
                    tail = bytes(buf)
                    buf.clear()
                    eof_sent.set()
                    ws.send_binary(build_audio_frame(tail, is_last=True))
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
            if not eof_sent.is_set():
                raise RuntimeError(f"{self.name} stream ended before final audio frame was sent")
            if not server_confirmed.is_set():
                if done.is_set():
                    raise RuntimeError(
                        f"{self.name} stream closed before final server frame confirmation"
                    )
                raise TimeoutError(
                    f"{self.name} timed out waiting for final server response after EOF"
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
            raise RuntimeError(reason or "Volcengine ASR provider is not configured")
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
