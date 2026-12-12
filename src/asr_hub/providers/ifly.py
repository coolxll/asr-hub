"""iFlytek (Xunfei) IME cloud ASR provider (IAT WebSocket + HMAC-SHA256, raw 16kHz PCM)."""

from __future__ import annotations

import base64
import email.utils
import hashlib
import hmac
import json
import queue
import threading
import time
import urllib.parse
from collections.abc import Callable
from typing import Any

from asr_hub.providers import _common as common
from asr_hub.providers.base import ASRResult, BaseASRProvider

HOST = "100ime-iat-api.xfyun.cn"
PATH = "/v2/iat"
APPID = "100IME"
API_KEY = "15461402826c8360ebcf1270cbba88e5"
API_SECRET = "sH8v2wSSxxHTy1UNfN6dFaSqVjlmR7BB"
CHUNK = 1280
LEAD = 6400
_BUSINESS = {
    "language": "zh_cn",
    "domain": "iat",
    "accent": "mandarin",
    "vad_eos": 3000,
    "dwa": "wpgs",
    "nunum": 1,
    "ptt": 1,
}


def _quote(text: str) -> str:
    return urllib.parse.quote(text, safe="-._~")


def _auth_url() -> str:
    date = email.utils.formatdate(usegmt=True)
    origin = f"host: {HOST}\ndate: {date}\nGET {PATH} HTTP/1.1"
    digest = hmac.new(API_SECRET.encode("utf-8"), origin.encode("utf-8"), hashlib.sha256).digest()
    signature = base64.b64encode(digest).decode("ascii")
    auth_origin = (
        f'api_key="{API_KEY}", algorithm="hmac-sha256", '
        f'headers="host date request-line", signature="{signature}"'
    )
    auth = base64.b64encode(auth_origin.encode("utf-8")).decode("ascii")
    return f"wss://{HOST}{PATH}?authorization={_quote(auth)}&date={_quote(date)}&host={_quote(HOST)}"


def _frame(
    status: int,
    audio: bytes,
    first: bool,
    sample_rate: int = 16000,
    business: dict[str, Any] | None = None,
) -> str:
    data = {
        "status": status,
        "format": f"audio/L16;rate={sample_rate}",
        "encoding": "raw",
        "audio": base64.b64encode(audio).decode("ascii"),
    }
    obj = (
        {"common": {"app_id": APPID}, "business": business or _BUSINESS, "data": data}
        if first
        else {"data": data}
    )
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _pgs_text(segs: dict[int, str], obj: dict[str, Any]) -> str | None:
    result = (obj.get("data") or {}).get("result")
    if not isinstance(result, dict):
        return None
    sn = result.get("sn")
    if not isinstance(sn, int):
        return None
    text = ""
    for word in result.get("ws") or []:
        candidates = word.get("cw") or []
        if candidates and isinstance(candidates[0].get("w"), str):
            text += candidates[0]["w"]
    if result.get("pgs") == "rpl":
        rg = result.get("rg") or []
        if len(rg) == 2:
            start, end = rg
            for key in [k for k in segs if not (k < start or k > end)]:
                segs.pop(key, None)
    segs[sn] = text
    return "".join(segs[k] for k in sorted(segs))


class IFlyProvider(BaseASRProvider):
    name = "ifly"
    label = "讯飞输入法 (iFlytek)"
    description = "iFlytek IME IAT cloud ASR via WSS + raw PCM (zero-config, no libopus needed)"
    requires_opus = False
    supports_streaming = True

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        t0 = time.monotonic()
        ws = common.ws_connect(_auth_url(), timeout=min(10.0, timeout))
        segs: dict[int, str] = {}
        latest_text = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def read_loop() -> None:
            while not stop.is_set():
                try:
                    data = ws.recv(0.5)
                except TimeoutError:
                    continue
                except Exception as exc:
                    if not stop.is_set():
                        error[0] = exc
                    done.set()
                    return
                try:
                    obj = json.loads(data.decode("utf-8", "replace"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("code", 0) != 0:
                    error[0] = RuntimeError(
                        f"iFlytek ASR error {obj.get('code')}: {obj.get('message') or 'failed'}"
                    )
                    done.set()
                    return
                text = _pgs_text(segs, obj)
                if text is not None:
                    latest_text[0] = text
                if (obj.get("data") or {}).get("status") == 2:
                    done.set()
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()

        try:
            padded = (b"\0" * LEAD) + pcm_bytes
            first = True
            for offset in range(0, len(padded), CHUNK):
                if done.is_set():
                    break
                chunk = padded[offset : offset + CHUNK]
                ws.send_text(_frame(0 if first else 1, chunk, first, sample_rate=sample_rate))
                first = False
            ws.send_text(_frame(2, b"", first, sample_rate=sample_rate))
            done.wait(min(10.0, max(4.0, timeout - (time.monotonic() - t0))))
        finally:
            stop.set()
            ws.close()
            reader.join(2.0)

        final_text = latest_text[0].strip()
        if error[0] is not None and not final_text:
            raise error[0]
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        cancel = cancel_event or threading.Event()
        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        t0 = time.monotonic()
        finish_t0: float | None = None
        ws = common.ws_connect(_auth_url(), timeout=min(10.0, timeout))
        segs: dict[int, str] = {}
        latest_text = [""]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def read_loop() -> None:
            while not stop.is_set():
                try:
                    data = ws.recv(0.5)
                except TimeoutError:
                    continue
                except Exception as exc:
                    if not stop.is_set():
                        error[0] = exc
                    done.set()
                    return
                try:
                    obj = json.loads(data.decode("utf-8", "replace"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(obj, dict):
                    continue
                if obj.get("code", 0) != 0:
                    error[0] = RuntimeError(
                        f"iFlytek ASR error {obj.get('code')}: {obj.get('message') or 'failed'}"
                    )
                    done.set()
                    return
                text = _pgs_text(segs, obj)
                if text is not None:
                    latest_text[0] = text
                    cleaned = text.strip()
                    if cleaned and cleaned != last_emitted[0] and not cancel.is_set():
                        last_emitted[0] = cleaned
                        try:
                            on_partial(cleaned)
                        except Exception:
                            pass
                if (obj.get("data") or {}).get("status") == 2:
                    done.set()
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()

        stream_business = {**_BUSINESS, "vad_eos": 10000}
        eof = False
        clean_finish = False
        try:
            buf = bytearray()
            lead_prepended = False
            first = True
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
                if not lead_prepended:
                    buf.extend(b"\0" * LEAD)
                    lead_prepended = True
                buf.extend(item)
                while len(buf) >= CHUNK and not done.is_set() and not cancel.is_set():
                    chunk = bytes(buf[:CHUNK])
                    del buf[:CHUNK]
                    ws.send_text(
                        _frame(
                            0 if first else 1,
                            chunk,
                            first,
                            sample_rate=sample_rate,
                            business=stream_business,
                        )
                    )
                    first = False

            if eof and not cancel.is_set():
                if not lead_prepended:
                    clean_finish = not done.is_set()
                elif not done.is_set():
                    while buf and not done.is_set() and not cancel.is_set():
                        chunk = bytes(buf[:CHUNK])
                        del buf[:CHUNK]
                        ws.send_text(
                            _frame(
                                0 if first else 1,
                                chunk,
                                first,
                                sample_rate=sample_rate,
                                business=stream_business,
                            )
                        )
                        first = False
                    if not done.is_set() and not cancel.is_set():
                        ws.send_text(
                            _frame(
                                2,
                                b"",
                                first,
                                sample_rate=sample_rate,
                                business=stream_business,
                            )
                        )
                        clean_finish = True
                        wait_deadline = time.monotonic() + min(10.0, max(4.0, timeout))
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

        if not eof or not clean_finish:
            raise error[0] or RuntimeError(f"{self.name} stream ended before EOF")

        if error[0] is not None:
            raise error[0]

        final_text = latest_text[0].strip()
        latency_ms = int((time.monotonic() - (finish_t0 if finish_t0 is not None else t0)) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)
