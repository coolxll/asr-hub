"""Qwen (Tongyi) IME cloud ASR provider (WSS + protobuf frames, raw 16kHz PCM)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import queue
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable
from typing import Any

from asr_hub.providers import _common as common
from asr_hub.providers._common import PBuf, StateStore, now_ms
from asr_hub.providers.base import ASRResult, BaseASRProvider

VE = "1.2.35.46"
ORIGIN = "https://www.qianwen.com"
HMAC_KEY = b"2d473b000fdb53e617446f805d4eaaacbb324bd16ee9f6d8237abd0ab79c5e48"
AES_KEY = b"a0a6237b2b735a54"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Safari/605.1.15 TONGYI_DESKTOP/0.1.0 QuarkPC/ime_voice"
)
CHUNK = 3840
LEAD = 6400
_DATA_FILE = "qwen_device.json"


def _qenc(text: str) -> str:
    return urllib.parse.quote(text, safe="-._~")


class _QwenAuth:
    def __init__(self, utdid: str) -> None:
        packed = b"\x4e\xa4" + common.aes_cbc_encrypt(AES_KEY, AES_KEY, utdid.encode("ascii"))
        self.ut = base64.b64encode(packed).decode("ascii")
        self.chid = f"{uuid.uuid4()}_1"
        self.reqt = str(now_ms())
        key = f"{self.ut}{VE}{self.chid}{self.reqt}".encode("utf-8")
        self.sign = "4ea4" + hmac.new(HMAC_KEY, key, hashlib.sha1).hexdigest()

    def query(self) -> str:
        return (
            f"chid={self.chid}&biz_id=ai_qwen_input&from=kkframenew_quark_asr"
            f"&uc_param_str=vepffrprsvchut&ut={_qenc(self.ut)}&ve={VE}&pf=8002&pr=qwen"
            f"&fr=mac&sv=release&ch=qianwen-ime"
        )

    def headers(self) -> list[tuple[str, str]]:
        return [
            ("clt-acs-ut", _qenc(self.ut)),
            ("clt-acs-ve", VE),
            ("clt-acs-kp", ""),
            ("clt-acs-reqt", self.reqt),
            ("clt-acs-wsgnver", "1"),
            ("clt-acs-request-params", "chid"),
            ("clt-acs-sign", self.sign),
            ("clt-acs-caer", "tlbe"),
            ("x-wpk-reqid", self.chid),
        ]


class QwenProvider(BaseASRProvider):
    name = "qwen"
    label = "千问输入法 (Qwen)"
    description = "Alibaba Qwen IME cloud ASR via WSS + raw PCM (zero-config, no libopus needed)"
    requires_opus = False
    supports_streaming = True

    def __init__(self, state_store: StateStore) -> None:
        self.state_store = state_store

    def _utdid(self) -> str:
        obj = self.state_store.load(_DATA_FILE)
        utdid = obj.get("utdid")
        if isinstance(utdid, str) and utdid:
            return utdid
        utdid = "VK" + uuid.uuid4().hex.upper()[:20]
        self.state_store.save(_DATA_FILE, {"utdid": utdid})
        return utdid

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        t0 = time.monotonic()
        auth = _QwenAuth(self._utdid())
        url = "wss://voice-input.qianwen.com/ws/v1/voice?" + auth.query()
        headers = [("Cache-Control", "no-cache"), ("User-Agent", UA), ("Origin", ORIGIN)] + auth.headers()
        ws = common.ws_connect(url, headers, timeout=min(10.0, timeout))

        session_id = [""]
        round_id = [""]
        latest_text = [""]
        done = threading.Event()
        stop = threading.Event()
        error: list[Exception | None] = [None]

        def walk(value: Any) -> None:
            if isinstance(value, dict):
                content = value.get("content")
                if isinstance(content, dict):
                    text = content.get("text")
                    if isinstance(text, str) and text.strip():
                        latest_text[0] = text
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        def handle(data: bytes) -> None:
            try:
                obj = json.loads(data.decode("utf-8", "replace"))
            except (ValueError, UnicodeError):
                return
            if not isinstance(obj, dict):
                return
            info = obj.get("data")
            if isinstance(info, dict):
                sid = info.get("sessionId")
                if isinstance(sid, str) and sid:
                    if not session_id[0]:
                        session_id[0] = sid
                        round_id[0] = info.get("roundId") or f"ro_{sid}_0"
                    new_round = info.get("newRoundId")
                    if new_round:
                        round_id[0] = new_round
                        done.set()
                        stop.set()
            walk(obj)

        def base_packet(route: str) -> PBuf:
            return (
                PBuf()
                .s(1, route)
                .s(2, auth.chid)
                .kv(3, "clt-acs-reqt", str(now_ms()))
                .kv(4, "roundId", round_id[0])
                .kv(4, "sessionId", session_id[0])
            )

        try:
            # Attach session
            reqt = str(now_ms())
            asr_cfg = {
                "body": {
                    "bitDepth": "16",
                    "channel": "mono",
                    "format": "pcm",
                    "maxEndSilence": "180000",
                    "maxStartSilence": "180000",
                    "sampleRate": str(sample_rate),
                    "type": "manualStreamStop",
                },
                "chid": auth.chid,
                "header": {"clt-acs-reqt": reqt, "ai_polish_mode": "off"},
                "param": {},
                "route": "/app/live/init",
            }
            pipe = {
                "biz_data": {},
                "biz_id": "ai_command",
                "chat_client": "native",
                "client_tm": reqt,
                "endpoint_config": {},
                "from": "kkframenew_quark_asr",
                "scene": "voice_input_assistant",
                "ai_polish_mode": "off",
            }
            attach = (
                PBuf()
                .s(1, "/voice_assistant/channel/attach")
                .s(2, auth.chid)
                .kv(3, "clt-acs-reqt", reqt)
                .kv(5, "asrConfig", json.dumps(asr_cfg, separators=(",", ":")))
                .kv(5, "pipelineContext", json.dumps(pipe, separators=(",", ":")))
                .kv(5, "trigger", "local_device")
            )
            ws.send_binary(bytes(attach.data))
            deadline = time.monotonic() + min(8.0, timeout)
            while not session_id[0] and time.monotonic() < deadline:
                try:
                    handle(ws.recv(min(2.0, deadline - time.monotonic())))
                except TimeoutError:
                    continue
            if not session_id[0]:
                raise RuntimeError("Qwen attach did not return sessionId")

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
                    handle(data)

            reader = threading.Thread(target=read_loop, daemon=True)
            reader.start()

            try:
                padded = (b"\0" * LEAD) + pcm_bytes
                for offset in range(0, len(padded), CHUNK):
                    if done.is_set():
                        break
                    chunk = padded[offset : offset + CHUNK]
                    if len(chunk) < CHUNK:
                        chunk = chunk.ljust(CHUNK, b"\0")
                    audio = PBuf().s(1, "audio").s(2, "pcm").b(3, chunk)
                    pkt = (
                        base_packet("/voice_assistant/channel/asr/send")
                        .kv(5, "streamInputState", "process")
                        .m(6, audio)
                    )
                    ws.send_binary(bytes(pkt.data))

                complete_pkt = base_packet("/voice_assistant/channel/asr/complete")
                ws.send_binary(bytes(complete_pkt.data))
                done.wait(min(6.0, max(2.0, timeout - (time.monotonic() - t0))))
            finally:
                stop.set()
                ws.close()
                reader.join(2.0)
        finally:
            ws.close()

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
        auth = _QwenAuth(self._utdid())
        url = "wss://voice-input.qianwen.com/ws/v1/voice?" + auth.query()
        headers = [("Cache-Control", "no-cache"), ("User-Agent", UA), ("Origin", ORIGIN)] + auth.headers()
        ws = common.ws_connect(url, headers, timeout=min(10.0, timeout))

        session_id = [""]
        round_id = [""]
        latest_text = [""]
        last_emitted = [""]
        done = threading.Event()
        stop = threading.Event()
        error: list[Exception | None] = [None]

        def walk(value: Any) -> None:
            if isinstance(value, dict):
                content = value.get("content")
                if isinstance(content, dict):
                    text = content.get("text")
                    if isinstance(text, str) and text.strip():
                        latest_text[0] = text
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)

        def handle(data: bytes) -> None:
            try:
                obj = json.loads(data.decode("utf-8", "replace"))
            except (ValueError, UnicodeError):
                return
            if not isinstance(obj, dict):
                return
            info = obj.get("data")
            if isinstance(info, dict):
                sid = info.get("sessionId")
                if isinstance(sid, str) and sid:
                    if not session_id[0]:
                        session_id[0] = sid
                        round_id[0] = info.get("roundId") or f"ro_{sid}_0"
                    new_round = info.get("newRoundId")
                    if new_round:
                        round_id[0] = new_round
                        done.set()
                        stop.set()
            walk(obj)
            cur = latest_text[0].strip()
            if cur and cur != last_emitted[0] and not cancel.is_set():
                last_emitted[0] = cur
                try:
                    on_partial(cur)
                except Exception:
                    pass

        def base_packet(route: str) -> PBuf:
            return (
                PBuf()
                .s(1, route)
                .s(2, auth.chid)
                .kv(3, "clt-acs-reqt", str(now_ms()))
                .kv(4, "roundId", round_id[0])
                .kv(4, "sessionId", session_id[0])
            )

        def send_chunk(chunk: bytes) -> None:
            audio = PBuf().s(1, "audio").s(2, "pcm").b(3, chunk)
            pkt = (
                base_packet("/voice_assistant/channel/asr/send")
                .kv(5, "streamInputState", "process")
                .m(6, audio)
            )
            ws.send_binary(bytes(pkt.data))

        try:
            reqt = str(now_ms())
            asr_cfg = {
                "body": {
                    "bitDepth": "16",
                    "channel": "mono",
                    "format": "pcm",
                    "maxEndSilence": "180000",
                    "maxStartSilence": "180000",
                    "sampleRate": str(sample_rate),
                    "type": "manualStreamStop",
                },
                "chid": auth.chid,
                "header": {"clt-acs-reqt": reqt, "ai_polish_mode": "off"},
                "param": {},
                "route": "/app/live/init",
            }
            pipe = {
                "biz_data": {},
                "biz_id": "ai_command",
                "chat_client": "native",
                "client_tm": reqt,
                "endpoint_config": {},
                "from": "kkframenew_quark_asr",
                "scene": "voice_input_assistant",
                "ai_polish_mode": "off",
            }
            attach = (
                PBuf()
                .s(1, "/voice_assistant/channel/attach")
                .s(2, auth.chid)
                .kv(3, "clt-acs-reqt", reqt)
                .kv(5, "asrConfig", json.dumps(asr_cfg, separators=(",", ":")))
                .kv(5, "pipelineContext", json.dumps(pipe, separators=(",", ":")))
                .kv(5, "trigger", "local_device")
            )
            ws.send_binary(bytes(attach.data))
            deadline = time.monotonic() + min(8.0, timeout)
            while not session_id[0] and time.monotonic() < deadline and not cancel.is_set():
                try:
                    handle(ws.recv(min(0.5, max(0.05, deadline - time.monotonic()))))
                except TimeoutError:
                    continue
            if cancel.is_set():
                return ASRResult(text="", provider=self.name, latency_ms=0)
            if not session_id[0]:
                raise RuntimeError("Qwen attach did not return sessionId")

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
                    handle(data)

            reader = threading.Thread(target=read_loop, daemon=True)
            reader.start()

            eof = False
            clean_finish = False
            try:
                buf = bytearray()
                lead_prepended = False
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
                        send_chunk(chunk)

                if eof and not cancel.is_set():
                    if not lead_prepended:
                        clean_finish = not done.is_set()
                    elif not done.is_set():
                        while buf and not done.is_set() and not cancel.is_set():
                            chunk = bytes(buf[:CHUNK])
                            del buf[:CHUNK]
                            if len(chunk) < CHUNK:
                                chunk = chunk.ljust(CHUNK, b"\0")
                            send_chunk(chunk)
                        if not done.is_set() and not cancel.is_set():
                            complete_pkt = base_packet("/voice_assistant/channel/asr/complete")
                            ws.send_binary(bytes(complete_pkt.data))
                            clean_finish = True
                            wait_deadline = time.monotonic() + min(8.0, max(2.0, timeout))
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
        finally:
            ws.close()

        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        if not eof or not clean_finish:
            raise error[0] or RuntimeError(f"{self.name} stream ended before EOF")

        if error[0] is not None:
            raise error[0]

        final_text = latest_text[0].strip()
        latency_ms = int((time.monotonic() - (finish_t0 if finish_t0 is not None else t0)) * 1000)
        return ASRResult(text=final_text, provider=self.name, latency_ms=latency_ms)
