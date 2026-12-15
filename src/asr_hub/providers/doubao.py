"""Doubao IME cloud ASR provider (protobuf over WSS + anonymous device registration + Opus)."""

from __future__ import annotations

import json
import queue
import secrets
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from typing import Any

from asr_hub.providers import _common as common
from asr_hub.providers._common import PBuf, StateStore, now_ms
from asr_hub.providers.base import ASRResult, BaseASRProvider

WS_URL = "wss://frontier-audio-ime-ws.doubao.com/ocean/api/v1/ws"
APP_ID = "401734"
OK = 20000000
APP_KEY = "OrnqKvSSrs"
FIRST = 1
MIDDLE = 3
LAST = 9
FRAME = 640  # 20ms @ 16kHz 16-bit mono
_BURST_SECONDS = 8.0  # Doubao server accepts ~10s burst before enforcing 1x real-time ingestion
_DATA_FILE = "doubao_device.json"

_APP = (
    ("aid", APP_ID),
    ("app_name", "oime"),
    ("channel", "official"),
    ("version_code", "100406010"),
    ("version_name", "1.4.6"),
    ("manifest_version_code", "100406010"),
    ("update_version_code", "100406010"),
    ("package", "com.bytedance.android.doubaoime"),
)
_PHONES = (
    ("google", "Pixel 7 Pro", "16", "36", "BP2A.250605.031.A2", "1080*2340", "420"),
    ("google", "Pixel 8", "15", "35", "AP4A.250205.002", "1080*2400", "420"),
    ("google", "Pixel 9", "15", "35", "AP4A.250205.002", "1080*2424", "420"),
    ("samsung", "SM-S9210", "14", "34", "UP1A.231005.007", "1080*2340", "480"),
    ("Xiaomi", "23127PN0CC", "14", "34", "UKQ1.230804.001", "1200*2670", "440"),
    ("vivo", "V2324A", "14", "34", "UP1A.231005.007", "1260*2800", "480"),
    ("OPPO", "PHZ110", "14", "34", "UKQ1.231108.001", "1264*2780", "480"),
)
_PHONE_KEYS = ("brand", "model", "os", "api", "build", "resolution", "dpi")


def _phone() -> dict[str, str]:
    return dict(zip(_PHONE_KEYS, secrets.choice(_PHONES), strict=True))


def _ua(phone: dict[str, str]) -> str:
    return (
        "com.bytedance.android.doubaoime/100406010 (Linux; U; Android {}; en_US; {}; "
        "Build/{}; Cronet/TTNetVersion:94cf429a 2025-11-17 QuicVersion:1f89f732 2025-05-08"
    ).format(phone["os"], phone["model"], phone["build"])


def _params(phone: dict[str, str]) -> list[tuple[str, str]]:
    return list(_APP) + [
        ("device_platform", "android"),
        ("os", "android"),
        ("os_api", phone["api"]),
        ("os_version", phone["os"]),
        ("device_type", phone["model"]),
        ("device_brand", phone["brand"]),
        ("device_model", phone["model"]),
        ("resolution", phone["resolution"]),
        ("dpi", phone["dpi"]),
        ("language", "zh"),
        ("timezone", "8"),
        ("access", "wifi"),
        ("rom", phone["build"]),
        ("rom_version", phone["build"]),
    ]


def _register(timeout: float = 10.0) -> dict[str, Any]:
    phone = _phone()
    cdid = str(uuid.uuid4())
    now = str(now_ms())
    params = _params(phone)
    header: dict[str, Any] = dict(params)
    header.update(
        {
            "device_id": 0,
            "install_id": 0,
            "cdid": cdid,
            "openudid": format(secrets.randbits(64), "016x"),
            "clientudid": str(uuid.uuid4()),
            "region": "CN",
            "tz_name": "Asia/Shanghai",
            "tz_offset": 28800,
            "sim_region": "cn",
            "carrier_region": "cn",
            "cpu_abi": "arm64-v8a",
            "build_serial": "unknown",
            "not_request_sender": 0,
            "sig_hash": "",
            "google_aid": "",
            "mc": "",
            "serial_number": "",
        }
    )
    body = json.dumps(
        {"magic_tag": "ss_app_log", "header": header, "_gen_time": int(now)},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    query = params + [("ssmix", "a"), ("_rticket", now), ("cdid", cdid), ("ac", "wifi")]
    url = "https://log-klink.zijieapi.com/service/2/device_register/?" + urllib.parse.urlencode(query)
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"User-Agent": _ua(phone), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    did = str(obj.get("device_id_str") or obj.get("device_id") or "")
    if not did or did == "0":
        raise RuntimeError("Doubao anonymous device registration rejected")
    return {"did": did, "phone": phone}


def _request(
    token: str,
    method: str,
    payload: str = "",
    audio: bytes = b"",
    rid: str = "",
    frame: int = 0,
) -> bytes:
    pb = PBuf()
    if token:
        pb.s(2, token)
    pb.s(3, "ASR").s(5, method)
    if payload:
        pb.s(6, payload)
    if audio:
        pb.b(7, audio)
    pb.s(8, rid)
    if frame:
        pb.v(9, frame)
    return bytes(pb.data)


def _parse_response(data: bytes) -> dict[str, Any]:
    fields = common.pb_parse(data)
    status = common.pb_varint(fields, 5) or 0
    if status >= 1 << 31:
        status -= 1 << 32
    return {
        "event": common.pb_string(fields, 4),
        "status": status,
        "message": common.pb_string(fields, 6),
        "result": common.pb_string(fields, 7),
    }


def _cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF


def _join_sentences(parts: list[str]) -> str:
    out = ""
    for text in parts:
        if not text:
            continue
        if out and not _cjk(out[-1]) and not _cjk(text[0]):
            out += " "
        out += text
    return out


class DoubaoProvider(BaseASRProvider):
    name = "doubao"
    label = "豆包输入法 (Doubao)"
    description = "ByteDance Doubao IME cloud ASR via WSS + Opus (zero-config)"
    requires_opus = True
    supports_streaming = True

    def __init__(self, state_store: StateStore) -> None:
        self.state_store = state_store

    def is_available(self) -> tuple[bool, str | None]:
        if common.find_libopus() is None:
            return False, "Missing libopus (install via 'brew install opus' or 'apt install libopus0')"
        return True, None

    def _load_device(self) -> dict[str, Any]:
        saved = self.state_store.load(_DATA_FILE)
        did = saved.get("did")
        phone = saved.get("phone")
        if isinstance(did, str) and did and isinstance(phone, dict) and all(k in phone for k in _PHONE_KEYS):
            return {"did": did, "phone": phone}
        device = _register()
        self.state_store.save(_DATA_FILE, device)
        return device

    def _expect(self, ws: common.WebSocket, event: str, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError(f"Doubao {event} timed out")
            resp = _parse_response(ws.recv(remain))
            if resp["event"].endswith("Failed"):
                raise RuntimeError(f"Doubao {resp['event']} {resp['status']} {resp['message']}")
            if resp["event"] == event:
                if resp["status"] != OK:
                    raise RuntimeError(f"Doubao {event} {resp['status']} {resp['message']}")
                return

    def _connect_and_handshake(self, timeout: float) -> tuple[common.WebSocket, str]:
        device = self._load_device()
        url = f"{WS_URL}?aid={APP_ID}&device_id={urllib.parse.quote(device['did'])}"
        headers = [
            ("User-Agent", _ua(device["phone"])),
            ("proto-version", "v2"),
            ("x-custom-keepalive", "true"),
        ]
        ws = common.ws_connect(url, headers, timeout=min(10.0, timeout))
        try:
            rid = str(uuid.uuid4())
            ws.send_binary(_request(APP_KEY, "StartTask", rid=rid))
            self._expect(ws, "TaskStarted", timeout=min(10.0, timeout))
            session = json.dumps(
                {
                    "audio_info": {"channel": 1, "format": "speech_opus", "sample_rate": 16000},
                    "enable_punctuation": True,
                    "enable_speech_rejection": True,
                    "extra": {
                        "app_name": "oime",
                        "cell_compress_rate": 8,
                        "did": device["did"],
                        "enable_asr_threepass": False,
                        "enable_asr_twopass": True,
                        "input_mode": "stream",
                    },
                },
                separators=(",", ":"),
            )
            ws.send_binary(_request(APP_KEY, "StartSession", session, rid=rid))
            self._expect(ws, "SessionStarted", timeout=min(10.0, timeout))
            return ws, rid
        except Exception:
            ws.close()
            raise

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        t0 = time.monotonic()
        try:
            ws, rid = self._connect_and_handshake(timeout)
        except Exception:
            self.state_store.delete(_DATA_FILE)
            ws, rid = self._connect_and_handshake(timeout)

        sentences: dict[int, str] = {}
        current = [""]
        next_index = [0]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def update_results(raw: str) -> None:
            try:
                obj = json.loads(raw)
            except (ValueError, TypeError):
                return
            results = obj.get("results") if isinstance(obj, dict) else None
            if not isinstance(results, list):
                return
            if not any(isinstance(r, dict) and "index" in r for r in results):
                first = results[0] if results else None
                text = first.get("text") if isinstance(first, dict) else None
                if isinstance(text, str) and text:
                    sentences.clear()
                    current[0] = text
                return
            for result in results:
                if not isinstance(result, dict):
                    continue
                text = result.get("text")
                if not isinstance(text, str) or not text:
                    continue
                extra = result.get("extra") or {}
                fin = extra.get("nonstream_result") is True or (
                    result.get("is_interim") is False and result.get("is_vad_finished") is True
                )
                if fin:
                    idx = result.get("index", next_index[0])
                    sentences[idx] = text
                    next_index[0] = max(next_index[0], idx + 1)
                    current[0] = ""
                else:
                    current[0] = text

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
                    resp = _parse_response(data)
                except Exception:
                    continue
                if resp["result"]:
                    update_results(resp["result"])
                if resp["event"].endswith("Failed"):
                    error[0] = RuntimeError(
                        f"Doubao {resp['event']} {resp['status']} {resp['message']}"
                    )
                    done.set()
                    return
                if resp["event"] == "SessionFinished":
                    done.set()
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()

        try:
            ts0 = now_ms()
            send_t0 = time.monotonic()
            index = 0
            total = len(pcm_bytes)
            audio_duration_s = total / (sample_rate * 2) if sample_rate else 0.0
            with common.OpusEncoder(
                16000, 5, application=common.OpusEncoder.APPLICATION_VOIP, sample_rate=sample_rate
            ) as encoder:
                offset = 0
                while offset < total and not done.is_set():
                    audio_s = index * 0.02
                    if audio_s > _BURST_SECONDS:
                        target_elapsed = audio_s - _BURST_SECONDS
                        delay = target_elapsed - (time.monotonic() - send_t0)
                        if delay > 0:
                            if done.wait(delay):
                                break
                    chunk = pcm_bytes[offset : offset + FRAME]
                    offset += FRAME
                    if len(chunk) < FRAME:
                        chunk = chunk.ljust(FRAME, b"\0")
                    packet = encoder.encode(chunk)
                    kind = FIRST if index == 0 else MIDDLE
                    meta = json.dumps({"extra": {}, "timestamp_ms": ts0 + index * 20}, separators=(",", ":"))
                    ws.send_binary(_request("", "TaskRequest", meta, packet, rid, kind))
                    index += 1

                if not done.is_set():
                    meta = json.dumps({"extra": {}, "timestamp_ms": ts0 + index * 20}, separators=(",", ":"))
                    ws.send_binary(_request("", "TaskRequest", meta, b"", rid, LAST))
                    ws.send_binary(_request(APP_KEY, "FinishSession", rid=rid))

            effective_timeout = max(timeout, audio_duration_s + 15.0)
            wait_sec = max(10.0, effective_timeout - (time.monotonic() - t0))
            done.wait(wait_sec)
        finally:
            stop.set()
            ws.close()
            reader.join(2.0)

        parts = [sentences[k] for k in sorted(sentences)]
        if current[0]:
            parts.append(current[0])
        final_text = _join_sentences(parts).strip()

        if error[0] is not None and not final_text:
            self.state_store.delete(_DATA_FILE)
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
        try:
            ws, rid = self._connect_and_handshake(timeout)
        except Exception:
            if cancel.is_set():
                return ASRResult(text="", provider=self.name, latency_ms=0)
            self.state_store.delete(_DATA_FILE)
            ws, rid = self._connect_and_handshake(timeout)

        sentences: dict[int, str] = {}
        current = [""]
        next_index = [0]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def combined_text() -> str:
            parts = [sentences[k] for k in sorted(sentences)]
            if current[0]:
                parts.append(current[0])
            return _join_sentences(parts).strip()

        def update_results(raw: str) -> None:
            try:
                obj = json.loads(raw)
            except (ValueError, TypeError):
                return
            results = obj.get("results") if isinstance(obj, dict) else None
            if not isinstance(results, list):
                return
            if not any(isinstance(r, dict) and "index" in r for r in results):
                first = results[0] if results else None
                text = first.get("text") if isinstance(first, dict) else None
                if isinstance(text, str) and text:
                    sentences.clear()
                    current[0] = text
            else:
                for result in results:
                    if not isinstance(result, dict):
                        continue
                    text = result.get("text")
                    if not isinstance(text, str) or not text:
                        continue
                    extra = result.get("extra") or {}
                    fin = extra.get("nonstream_result") is True or (
                        result.get("is_interim") is False and result.get("is_vad_finished") is True
                    )
                    if fin:
                        idx = result.get("index", next_index[0])
                        sentences[idx] = text
                        next_index[0] = max(next_index[0], idx + 1)
                        current[0] = ""
                    else:
                        current[0] = text
            combined = combined_text()
            if combined and combined != last_emitted[0] and not cancel.is_set():
                last_emitted[0] = combined
                try:
                    on_partial(combined)
                except Exception:
                    pass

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
                    resp = _parse_response(data)
                except Exception:
                    continue
                if resp["result"]:
                    update_results(resp["result"])
                if resp["event"].endswith("Failed"):
                    error[0] = RuntimeError(
                        f"Doubao {resp['event']} {resp['status']} {resp['message']}"
                    )
                    done.set()
                    return
                if resp["event"] == "SessionFinished":
                    done.set()
                    return

        reader = threading.Thread(target=read_loop, daemon=True)
        reader.start()

        eof = False
        clean_finish = False
        try:
            ts0 = now_ms()
            send_t0: float | None = None
            index = 0
            buf = bytearray()

            with common.OpusEncoder(
                16000, 5, application=common.OpusEncoder.APPLICATION_VOIP, sample_rate=sample_rate
            ) as encoder:
                def send_frame(chunk: bytes) -> None:
                    nonlocal index, send_t0
                    if send_t0 is None:
                        send_t0 = time.monotonic()
                    audio_s = index * 0.02
                    if audio_s > _BURST_SECONDS:
                        target_elapsed = audio_s - _BURST_SECONDS
                        delay = target_elapsed - (time.monotonic() - send_t0)
                        while delay > 0 and not done.is_set() and not cancel.is_set():
                            done.wait(min(0.1, delay))
                            delay = target_elapsed - (time.monotonic() - send_t0)
                        if done.is_set() or cancel.is_set():
                            return
                    if len(chunk) < FRAME:
                        chunk = chunk.ljust(FRAME, b"\0")
                    packet = encoder.encode(chunk)
                    kind = FIRST if index == 0 else MIDDLE
                    meta = json.dumps({"extra": {}, "timestamp_ms": ts0 + index * 20}, separators=(",", ":"))
                    ws.send_binary(_request("", "TaskRequest", meta, packet, rid, kind))
                    index += 1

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
                    buf.extend(item)
                    while len(buf) >= FRAME and not done.is_set() and not cancel.is_set():
                        chunk = bytes(buf[:FRAME])
                        del buf[:FRAME]
                        send_frame(chunk)

                if eof and not done.is_set() and not cancel.is_set():
                    while buf and not done.is_set() and not cancel.is_set():
                        chunk = bytes(buf[:FRAME])
                        del buf[:FRAME]
                        send_frame(chunk)
                    if index == 0:
                        clean_finish = not done.is_set()
                    elif not done.is_set() and not cancel.is_set():
                        meta = json.dumps({"extra": {}, "timestamp_ms": ts0 + index * 20}, separators=(",", ":"))
                        ws.send_binary(_request("", "TaskRequest", meta, b"", rid, LAST))
                        ws.send_binary(_request(APP_KEY, "FinishSession", rid=rid))
                        clean_finish = True
                        wait_deadline = time.monotonic() + min(12.0, max(4.0, timeout))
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
            if error[0] is not None:
                self.state_store.delete(_DATA_FILE)
                raise error[0]
            raise RuntimeError(f"{self.name} stream ended before EOF")

        if error[0] is not None:
            self.state_store.delete(_DATA_FILE)
            raise error[0]

        final_text = combined_text()
        latency_ms = int((time.monotonic() - (finish_t0 if finish_t0 is not None else t0)) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)
