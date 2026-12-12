"""Deepgram Nova cloud ASR provider (REST batch + WebSocket streaming)."""

from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
from collections.abc import Callable
from typing import Any

import httpx

from asr_hub.config import DeepgramASRConfig
from asr_hub.glossary import parse_glossary
from asr_hub.providers import _common as common
from asr_hub.providers.base import ASRResult, BaseASRProvider

DEFAULT_DEEPGRAM_BASE_URL = "https://api.deepgram.com"
CHUNK_BYTES = 3200  # 100 ms of 16kHz 16-bit mono PCM
MAX_KEYTERMS = 100
KEEPALIVE_INTERVAL_SECONDS = 4.0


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


def _supports_keyterm(model: str) -> bool:
    return (model or "").strip().lower().startswith("nova-3")


def _normalize_listen_url(base_url: str, *, websocket: bool) -> str:
    raw = (base_url or DEFAULT_DEEPGRAM_BASE_URL).strip()
    if not raw:
        raw = DEFAULT_DEEPGRAM_BASE_URL
    if "://" in raw:
        parts = urllib.parse.urlsplit(raw)
    elif raw.startswith("//"):
        parts = urllib.parse.urlsplit(f"https:{raw}")
    elif raw.startswith("/"):
        raise ValueError(f"Invalid Deepgram base_url (missing host): {base_url!r}")
    else:
        parts = urllib.parse.urlsplit(f"https://{raw}")

    if not parts.netloc or not parts.hostname:
        raise ValueError(f"Invalid Deepgram base_url (missing host): {base_url!r}")

    scheme = parts.scheme.lower()
    if websocket:
        if scheme == "https":
            scheme = "wss"
        elif scheme == "http":
            scheme = "ws"
        elif scheme not in ("ws", "wss"):
            scheme = "wss"
    else:
        if scheme == "wss":
            scheme = "https"
        elif scheme == "ws":
            scheme = "http"
        elif scheme not in ("http", "https"):
            scheme = "https"

    path = parts.path.rstrip("/")
    if path.endswith("/v1/listen"):
        final_path = path
    elif path.endswith("/v1"):
        final_path = f"{path}/listen"
    else:
        final_path = f"{path}/v1/listen"
    return urllib.parse.urlunsplit((scheme, parts.netloc, final_path, "", ""))


def _extract_batch_transcript(payload: dict[str, Any]) -> str:
    results = payload.get("results")
    if not isinstance(results, dict):
        return ""
    channels = results.get("channels")
    if not isinstance(channels, list) or not channels:
        return ""
    first_channel = channels[0]
    if not isinstance(first_channel, dict):
        return ""
    alternatives = first_channel.get("alternatives")
    if not isinstance(alternatives, list) or not alternatives:
        return ""
    first_alt = alternatives[0]
    if not isinstance(first_alt, dict):
        return ""
    transcript = first_alt.get("transcript")
    return str(transcript).strip() if isinstance(transcript, str) else ""


def _extract_stream_transcript(payload: dict[str, Any]) -> str | None:
    channel = payload.get("channel")
    if not isinstance(channel, dict):
        return None
    alternatives = channel.get("alternatives")
    if not isinstance(alternatives, list) or not alternatives:
        return ""
    first_alt = alternatives[0]
    if not isinstance(first_alt, dict):
        return ""
    transcript = first_alt.get("transcript")
    return str(transcript).strip() if isinstance(transcript, str) else ""


class DeepgramProvider(BaseASRProvider):
    """Deepgram Nova cloud ASR provider (HTTP batch + WebSocket streaming)."""

    name = "deepgram"
    label = "Deepgram (Nova 流式)"
    description = "Deepgram Nova cloud ASR (REST batch + WebSocket streaming)"
    kind = "remote"
    requires_opus = False
    supports_streaming = True
    install_hint: str | None = None

    def __init__(
        self,
        config: DeepgramASRConfig,
        glossary_terms: list[str] | None = None,
    ) -> None:
        self.config = config
        self.glossary_terms: list[str] = list(glossary_terms) if glossary_terms else []

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, "Disabled in config (enable deepgram_asr and set api_key)"
        if not (self.config.api_key or "").strip():
            return False, "Missing deepgram_asr.api_key"
        return True, None

    def _effective_timeout(self, timeout: float) -> float:
        cfg_timeout = getattr(self.config, "timeout_seconds", 45.0)
        if isinstance(cfg_timeout, (int, float)) and cfg_timeout > 0:
            return min(float(timeout), float(cfg_timeout))
        return float(timeout)

    def _build_query_params(
        self,
        *,
        sample_rate: int,
        streaming: bool,
    ) -> list[tuple[str, str]]:
        model = (self.config.model or "nova-3").strip()
        params: list[tuple[str, str]] = [
            ("model", model),
            ("smart_format", "true" if self.config.smart_format else "false"),
            ("encoding", "linear16"),
            ("sample_rate", str(int(sample_rate))),
            ("channels", "1"),
        ]
        language = (self.config.language or "").strip()
        if language:
            params.append(("language", language))
        if streaming:
            params.append(("interim_results", "true"))

        if self.glossary_terms and _supports_keyterm(model):
            parsed = parse_glossary(self.glossary_terms)
            for term in parsed.prompt_terms[:MAX_KEYTERMS]:
                params.append(("keyterm", term))
        return params

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "Deepgram ASR provider is not configured")
        if not pcm_bytes:
            return ASRResult(text="", provider=self.name, latency_ms=0)

        t0 = time.monotonic()
        url = _normalize_listen_url(self.config.base_url, websocket=False)
        params = self._build_query_params(sample_rate=sample_rate, streaming=False)
        headers = {
            "Authorization": f"Token {self.config.api_key.strip()}",
            "Content-Type": "application/octet-stream",
        }
        req_timeout = self._effective_timeout(timeout)

        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(url, headers=headers, params=params, content=pcm_bytes)
            resp.raise_for_status()
            payload = resp.json()

        if not isinstance(payload, dict):
            raise RuntimeError("Deepgram ASR returned non-object JSON payload")
        if payload.get("err_code") or payload.get("err_msg"):
            raise RuntimeError(
                f"Deepgram ASR error ({payload.get('err_code', 'unknown')}): "
                f"{payload.get('err_msg') or 'request failed'}"
            )

        text = _extract_batch_transcript(payload)
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(text=text, provider=self.name, latency_ms=latency_ms)

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "Deepgram ASR provider is not configured")

        cancel = cancel_event or threading.Event()
        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        t0 = time.monotonic()
        finish_t0: float | None = None
        eff_timeout = self._effective_timeout(timeout)
        ws_base = _normalize_listen_url(self.config.base_url, websocket=True)
        params = self._build_query_params(sample_rate=sample_rate, streaming=True)
        ws_url = f"{ws_base}?{urllib.parse.urlencode(params)}"
        headers = [("Authorization", f"Token {self.config.api_key.strip()}")]

        ws = common.ws_connect(ws_url, headers, timeout=min(10.0, eff_timeout))

        finalized_segments: list[str] = []
        current_interim = [""]
        latest_text = [""]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()
        close_sent = threading.Event()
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
                    obj = json.loads(raw.decode("utf-8", "replace"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(obj, dict):
                    continue

                msg_type = str(obj.get("type") or "")
                if msg_type == "Error" or obj.get("err_code") or obj.get("error"):
                    err_msg = (
                        obj.get("description")
                        or obj.get("message")
                        or obj.get("err_msg")
                        or obj.get("error")
                        or "Deepgram stream failed"
                    )
                    error[0] = RuntimeError(f"Deepgram ASR error: {err_msg}")
                    done.set()
                    return

                if msg_type == "Metadata":
                    if close_sent.is_set():
                        server_confirmed.set()
                        done.set()
                        return
                    continue

                transcript = _extract_stream_transcript(obj)
                if transcript is not None:
                    is_final = bool(obj.get("is_final", False))
                    if is_final:
                        if transcript:
                            finalized_segments.append(transcript)
                        current_interim[0] = ""
                    else:
                        current_interim[0] = transcript

                    combined = _join_segments(finalized_segments, current_interim[0])
                    latest_text[0] = combined
                    if combined and combined != last_emitted[0] and not cancel.is_set():
                        last_emitted[0] = combined
                        try:
                            on_partial(combined)
                        except Exception:
                            pass

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()

        eof = False
        has_audio = False
        last_activity = time.monotonic()
        poll_interval = (
            min(0.1, max(0.01, KEEPALIVE_INTERVAL_SECONDS / 2.0))
            if KEEPALIVE_INTERVAL_SECONDS > 0
            else 0.1
        )
        try:
            buf = bytearray()
            while not done.is_set() and not cancel.is_set():
                try:
                    item = audio_queue.get(timeout=poll_interval)
                except queue.Empty:
                    if (
                        KEEPALIVE_INTERVAL_SECONDS > 0
                        and not done.is_set()
                        and not cancel.is_set()
                    ):
                        now = time.monotonic()
                        if (now - last_activity) >= KEEPALIVE_INTERVAL_SECONDS:
                            ws.send_text(json.dumps({"type": "KeepAlive"}, separators=(",", ":")))
                            last_activity = now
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
                    last_activity = time.monotonic()

            if eof and has_audio and not done.is_set() and not cancel.is_set():
                while buf and not done.is_set() and not cancel.is_set():
                    chunk = bytes(buf[:CHUNK_BYTES])
                    del buf[:CHUNK_BYTES]
                    ws.send_binary(chunk)
                if not done.is_set() and not cancel.is_set():
                    close_sent.set()
                    ws.send_text(json.dumps({"type": "CloseStream"}, separators=(",", ":")))
                    wait_deadline = time.monotonic() + eff_timeout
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
            reader.join(2.0)

        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        if error[0] is not None:
            raise error[0]

        if not eof:
            raise RuntimeError(f"{self.name} stream ended before EOF")

        if has_audio:
            if not close_sent.is_set():
                raise RuntimeError(f"{self.name} stream ended before CloseStream was sent")
            if not server_confirmed.is_set():
                raise TimeoutError(
                    f"{self.name} timed out waiting for server completion after CloseStream"
                )

        final_text = latest_text[0].strip()
        latency_ms = int((time.monotonic() - (finish_t0 if finish_t0 is not None else t0)) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)
