"""Baidu IME cloud ASR provider (HTTPS chunked up/down + deflate header + Opus)."""

from __future__ import annotations

import http.client
import json
import queue
import socket
import struct
import threading
import time
import uuid
import zlib
from collections.abc import Callable

from asr_hub.providers import _common as common
from asr_hub.providers._common import StateStore
from asr_hub.providers.base import ASRResult, BaseASRProvider

HOST = "vse.baidu.com"
BASE = "/v2"
VER = "4.8.3.285"
PID = 597
KEY = "com.baidu.input_nlu"
APP = "com.baidu.input"
PACK = 8
FRAME = 640
LEAD = 6400
_REALTIME_LOG = b'{"realtime-log":"INPUT&a1&13.3.16.2&0&com.baidu.input"}'
_DATA_FILE = "baidu_device.json"


def _pkt(typ: int, payload: bytes) -> bytes:
    return struct.pack("<I", len(payload) + 1) + bytes([typ]) + payload


def _start_pkt(sn: str, cuid: str, sample_rate: int = 16000) -> bytes:
    obj = {
        "key": KEY,
        "appid": PID,
        "pam": "",
        "vp_pam": "",
        "wwd": "",
        "ctl": '{"s_wake":true,"s_sdk_vad_mode":1,"s_link_switch":"ws"}',
        "cuid": cuid,
        "sdk_vad_mode": 0,
        "pfm": "",
        "ver": VER,
        "use_mapping": 0,
        "map_multi_info": "",
        "pid": PID,
        "smr": sample_rate,
        "trig": 0,
        "enable_combined_tts": 1,
        "sn": sn,
        "lsn": sn,
        "rgn_id": "",
        "app": APP,
        "offline_auth_ctrl": 0,
        "cid": 0,
        "prop_list": [10005],
        "debug": 0,
        "msn": sn,
        "crt": 0,
        "dep": '{"pkg":"com.apple.mobilenotes"}',
        "cookie": "",
        "masr": 0,
        "midx": 1,
        "fun": 537198592,
    }
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    deflated = compressor.compress(raw) + compressor.flush()
    payload = (
        b"u{"
        + bytes([8, 0, 0, 0, 0, 0, 0, 3])
        + deflated
        + struct.pack("<I", zlib.crc32(raw) & 0xFFFFFFFF)
        + struct.pack("<I", len(raw))
    )
    return _pkt(0, payload)


class BaiduProvider(BaseASRProvider):
    name = "baidu"
    label = "百度输入法 (Baidu)"
    description = "Baidu IME cloud ASR via chunked HTTPS + Opus (zero-config)"
    requires_opus = True
    supports_streaming = True

    def __init__(self, state_store: StateStore) -> None:
        self.state_store = state_store

    def is_available(self) -> tuple[bool, str | None]:
        if common.find_libopus() is None:
            return False, "Missing libopus (install via 'brew install opus' or 'apt install libopus0')"
        return True, None

    def _cuid(self) -> str:
        saved = self.state_store.load(_DATA_FILE)
        value = saved.get("cuid")
        if isinstance(value, str) and value:
            return value
        value = f"{uuid.uuid4().hex.upper()}|{common.rand_lower(9).upper()}"
        self.state_store.save(_DATA_FILE, {"cuid": value})
        return value

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        t0 = time.monotonic()
        sn = uuid.uuid4().hex
        cuid = self._cuid()
        conn_timeout = min(15.0, timeout)

        down_conn = http.client.HTTPSConnection(HOST, timeout=conn_timeout)
        up_conn = http.client.HTTPSConnection(HOST, timeout=conn_timeout)

        latest_text = [""]
        error: list[Exception | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def write_up(data: bytes) -> None:
            up_conn.send(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")

        def send_batch(batch: list[bytes], first: bool) -> None:
            payload = (b"\x44\x00\x00\x00" if first else b"") + b"".join(batch)
            write_up(_pkt(1, payload))

        def read_exact(resp: http.client.HTTPResponse, n: int) -> bytes:
            out = b""
            while len(out) < n:
                chunk = resp.read(n - len(out))
                if not chunk:
                    raise ConnectionError("Baidu downstream closed")
                out += chunk
            return out

        def read_loop() -> None:
            try:
                resp = down_conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"Baidu downstream HTTP {resp.status}")
                while not stop.is_set():
                    head = read_exact(resp, 4)
                    n = struct.unpack("<I", head)[0]
                    if n == 0 or n > 1_000_000:
                        raise RuntimeError("Invalid Baidu downstream frame length")
                    frame = read_exact(resp, n)
                    typ, body = frame[0], frame[1:]
                    if typ in (243, 244) or not body:
                        if typ == 243:
                            done.set()
                            break
                        continue
                    try:
                        obj = json.loads(body.decode("utf-8", "replace"))
                    except (ValueError, UnicodeError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    result = obj.get("result")
                    if isinstance(result, dict):
                        words = result.get("word") or []
                        if words and isinstance(words[0], str):
                            latest_text[0] = words[0]
                    err_no = obj.get("err_no") or 0
                    if err_no != 0 and not latest_text[0]:
                        error[0] = RuntimeError(f"Baidu ASR error {err_no}: {obj.get('err_msg') or 'failed'}")
                        done.set()
                        break
                    if obj.get("result_type") == "TS_RESULT_TYPE_ONEBSET":
                        done.set()
                        break
            except Exception as exc:
                if not stop.is_set():
                    error[0] = exc
            finally:
                done.set()

        reader: threading.Thread | None = None
        try:
            down_conn.request(
                "POST",
                f"{BASE}/down?sn={sn}",
                body=b"",
                headers={"Content-Type": "text/json", "Accept-Encoding": "identity"},
            )
            up_conn.putrequest("POST", f"{BASE}/up?sn={sn}")
            up_conn.putheader("Content-Type", "application/octet-stream")
            up_conn.putheader("Transfer-Encoding", "chunked")
            up_conn.endheaders()
            write_up(_start_pkt(sn, cuid, sample_rate=sample_rate))
            write_up(_pkt(5, _REALTIME_LOG))

            reader = threading.Thread(target=read_loop, daemon=True)
            reader.start()

            padded = (b"\0" * LEAD) + pcm_bytes
            batch: list[bytes] = []
            first = True
            with common.OpusEncoder(
                32000,
                10,
                application=common.OpusEncoder.APPLICATION_AUDIO,
                vbr=0,
                sample_rate=sample_rate,
            ) as encoder:
                for offset in range(0, len(padded), FRAME):
                    if done.is_set():
                        break
                    frame = padded[offset : offset + FRAME]
                    if len(frame) < FRAME:
                        frame = frame.ljust(FRAME, b"\0")
                    batch.append(encoder.encode_baidu(frame))
                    if len(batch) >= PACK:
                        send_batch(batch, first)
                        first = False
                        batch = []
                if batch:
                    send_batch(batch, first)

            write_up(_pkt(9, b""))
            write_up(_pkt(7, b""))
            try:
                up_conn.send(b"0\r\n\r\n")
            except Exception:
                pass

            done.wait(min(10.0, max(3.0, timeout - (time.monotonic() - t0))))
        finally:
            stop.set()
            for conn in (up_conn, down_conn):
                try:
                    conn.close()
                except Exception:
                    pass
            if reader is not None:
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
        sn = uuid.uuid4().hex
        cuid = self._cuid()
        conn_timeout = min(15.0, timeout)

        down_conn = http.client.HTTPSConnection(HOST, timeout=conn_timeout)
        up_conn = http.client.HTTPSConnection(HOST, timeout=conn_timeout)

        latest_text = [""]
        last_emitted = [""]
        error: list[Exception | None] = [None]
        down_sock_ref: list[object | None] = [None]
        up_sock_ref: list[object | None] = [None]
        done = threading.Event()
        stop = threading.Event()

        def write_up(data: bytes) -> None:
            up_conn.send(f"{len(data):X}\r\n".encode("ascii") + data + b"\r\n")

        def send_batch(batch: list[bytes], first: bool) -> None:
            payload = (b"\x44\x00\x00\x00" if first else b"") + b"".join(batch)
            write_up(_pkt(1, payload))

        def read_exact(resp: http.client.HTTPResponse, n: int) -> bytes | None:
            out = b""
            while len(out) < n:
                if stop.is_set() or cancel.is_set():
                    return None
                chunk = resp.read(n - len(out))
                if not chunk:
                    raise ConnectionError("Baidu downstream closed")
                out += chunk
            return out

        def read_loop() -> None:
            try:
                resp = down_conn.getresponse()
                if resp.status != 200:
                    raise RuntimeError(f"Baidu downstream HTTP {resp.status}")
                sock = (
                    getattr(down_conn, "sock", None)
                    or getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
                    or down_sock_ref[0]
                )
                if sock is not None:
                    down_sock_ref[0] = sock
                    if hasattr(sock, "settimeout"):
                        sock.settimeout(None)
                while not stop.is_set() and not cancel.is_set():
                    head = read_exact(resp, 4)
                    if head is None:
                        break
                    n = struct.unpack("<I", head)[0]
                    if n == 0 or n > 1_000_000:
                        raise RuntimeError("Invalid Baidu downstream frame length")
                    frame = read_exact(resp, n)
                    if frame is None:
                        break
                    typ, body = frame[0], frame[1:]
                    if typ in (243, 244) or not body:
                        if typ == 243:
                            done.set()
                            break
                        continue
                    try:
                        obj = json.loads(body.decode("utf-8", "replace"))
                    except (ValueError, UnicodeError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    result = obj.get("result")
                    if isinstance(result, dict):
                        words = result.get("word") or []
                        if words and isinstance(words[0], str):
                            latest_text[0] = words[0]
                            cleaned = words[0].strip()
                            if cleaned and cleaned != last_emitted[0] and not cancel.is_set():
                                last_emitted[0] = cleaned
                                try:
                                    on_partial(cleaned)
                                except Exception:
                                    pass
                    err_no = obj.get("err_no") or 0
                    if err_no != 0:
                        error[0] = RuntimeError(f"Baidu ASR error {err_no}: {obj.get('err_msg') or 'failed'}")
                        done.set()
                        break
                    if obj.get("result_type") == "TS_RESULT_TYPE_ONEBSET":
                        done.set()
                        break
            except Exception as exc:
                if not stop.is_set() and not cancel.is_set():
                    error[0] = exc
            finally:
                done.set()

        reader: threading.Thread | None = None
        eof = False
        clean_finish = False
        try:
            down_conn.request(
                "POST",
                f"{BASE}/down?sn={sn}",
                body=b"",
                headers={"Content-Type": "text/json", "Accept-Encoding": "identity"},
            )
            down_sock_ref[0] = getattr(down_conn, "sock", None)
            up_conn.putrequest("POST", f"{BASE}/up?sn={sn}")
            up_conn.putheader("Content-Type", "application/octet-stream")
            up_conn.putheader("Transfer-Encoding", "chunked")
            up_conn.endheaders()
            up_sock_ref[0] = getattr(up_conn, "sock", None)
            write_up(_start_pkt(sn, cuid, sample_rate=sample_rate))
            write_up(_pkt(5, _REALTIME_LOG))

            reader = threading.Thread(target=read_loop, daemon=True)
            reader.start()

            buf = bytearray()
            batch: list[bytes] = []
            lead_prepended = False
            first = True
            with common.OpusEncoder(
                32000,
                10,
                application=common.OpusEncoder.APPLICATION_AUDIO,
                vbr=0,
                sample_rate=sample_rate,
            ) as encoder:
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
                    while len(buf) >= FRAME and not done.is_set() and not cancel.is_set():
                        frame = bytes(buf[:FRAME])
                        del buf[:FRAME]
                        batch.append(encoder.encode_baidu(frame))
                        if len(batch) >= PACK:
                            send_batch(batch, first)
                            first = False
                            batch = []

                if eof and lead_prepended and not done.is_set() and not cancel.is_set():
                    while buf and not done.is_set() and not cancel.is_set():
                        frame = bytes(buf[:FRAME])
                        del buf[:FRAME]
                        if len(frame) < FRAME:
                            frame = frame.ljust(FRAME, b"\0")
                        batch.append(encoder.encode_baidu(frame))
                        if len(batch) >= PACK:
                            send_batch(batch, first)
                            first = False
                            batch = []
                    if batch and not done.is_set() and not cancel.is_set():
                        send_batch(batch, first)
                        first = False
                        batch = []

            if eof and not cancel.is_set():
                if not lead_prepended:
                    clean_finish = not done.is_set()
                elif not done.is_set():
                    write_up(_pkt(9, b""))
                    write_up(_pkt(7, b""))
                    try:
                        up_conn.send(b"0\r\n\r\n")
                    except Exception:
                        pass
                    clean_finish = True
                    wait_deadline = time.monotonic() + min(10.0, max(3.0, timeout))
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
            seen_socks: set[int] = set()
            for sock in (
                up_sock_ref[0],
                getattr(up_conn, "sock", None),
                down_sock_ref[0],
                getattr(down_conn, "sock", None),
            ):
                if sock is not None and id(sock) not in seen_socks:
                    seen_socks.add(id(sock))
                    try:
                        sock.shutdown(socket.SHUT_RDWR)  # type: ignore[attr-defined]
                    except OSError:
                        pass
            for conn in (up_conn, down_conn):
                try:
                    conn.close()
                except Exception:
                    pass
            if reader is not None:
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
