"""WeType (WeChat IME) cloud ASR provider (protobuf over WSS + snappy + AES-256-ECB + secp128r1 + Opus)."""

from __future__ import annotations

import hashlib
import queue
import secrets
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from asr_hub.providers import _common as common
from asr_hub.providers._common import PBuf, StateStore, now_ms
from asr_hub.providers.base import ASRResult, BaseASRProvider

HOST = "wetype.weixin.qq.com"
SIGN_KEY = "zN7rB3bL4pO8jW1o"
BOOT_KEY = b"D4Y5U3Y2M0C0T7N4P1P7O2N6E1I2Y1U6"
VERSION = "2.2.3(657)"
OS_TYPE = "5"
PLATFORM = "2"
DEVICE_MODEL = "Mac16,12"
CMD_DH = 2147483646
CMD_UIN = 0x7FFFFDFD
CMD_NOTIFY = 8074
CMD_VOICE = 4548
PACKETS_PER_REQUEST = 6
FRAME_BYTES = 640
LEAD = 6400
_DATA_FILE = "wetype_device.json"


def _md5_upper(data: bytes) -> str:
    return hashlib.md5(data).hexdigest().upper()


class _PointOps:
    P = 0xFFFFFFFDFFFFFFFFFFFFFFFFFFFFFFFF
    A = 0xFFFFFFFDFFFFFFFFFFFFFFFFFFFFFFFC
    N = 0xFFFFFFFE0000000075A30D1B9038A115
    G = (0x161FF7528B899B2D0C28607CA52C5B86, 0xCF5AC8395BAFEB13C02DA292DDED7A83)

    @classmethod
    def _add_point(cls, p: tuple[int, int] | None, q: tuple[int, int] | None) -> tuple[int, int] | None:
        if p is None:
            return q
        if q is None:
            return p
        x1, y1 = p
        x2, y2 = q
        if x1 == x2 and (y1 + y2) % cls.P == 0:
            return None
        if p == q:
            slope = (3 * x1 * x1 + cls.A) * pow(2 * y1, cls.P - 2, cls.P) % cls.P
        else:
            slope = (y2 - y1) * pow((x2 - x1) % cls.P, cls.P - 2, cls.P) % cls.P
        x3 = (slope * slope - x1 - x2) % cls.P
        return x3, (slope * (x1 - x3) - y1) % cls.P

    @classmethod
    def _multiply(cls, k: int, point: tuple[int, int]) -> tuple[int, int] | None:
        result = None
        addend: tuple[int, int] | None = point
        while k:
            if k & 1:
                result = cls._add_point(result, addend)
            if addend is not None:
                addend = cls._add_point(addend, addend)
            k >>= 1
        return result

    @classmethod
    def keypair(cls) -> tuple[int, str]:
        k = secrets.randbelow(cls.N - 1) + 1
        pt = cls._multiply(k, cls.G)
        assert pt is not None
        x, y = pt
        return k, f"04{x:032X}{y:032X}"

    @classmethod
    def shared_x(cls, k: int, public: str) -> str:
        if len(public) != 66 or not public.startswith("04"):
            raise ValueError("Invalid WeType server public key")
        x = int(public[2:34], 16)
        y = int(public[34:], 16)
        point = cls._multiply(k, (x, y))
        if point is None:
            raise ValueError("WeType ECDH key exchange failed")
        return f"{point[0]:032X}"


class _WeTypeClient:
    def __init__(self, state_store: StateStore, timeout: float = 15.0) -> None:
        self.state_store = state_store
        self.timeout = timeout
        self.ws: common.WebSocket | None = None
        self.task = 0
        self.uin = "0"
        self.device = ""
        self.session_key: bytes | None = None
        self.server_public = ""
        self.uin_token = ""

    def open(self) -> None:
        self.ws = common.ws_connect(
            f"wss://{HOST}/",
            [("Sec-WebSocket-Protocol", "wxws_pb")],
            timeout=min(10.0, self.timeout),
        )
        try:
            self._handshake()
        except Exception:
            self.close()
            raise

    def _key(self) -> bytes:
        if self.session_key is None:
            raise RuntimeError("WeType session key missing")
        return self.session_key

    def _handshake(self) -> None:
        self._roundtrip("/timestamp", b"", 0, "1", "")
        saved = self.state_store.load(_DATA_FILE)
        device = saved.get("device")
        uin = saved.get("uin")
        if isinstance(device, str) and device and isinstance(uin, str) and uin:
            self.device = device
            self.uin = uin
            try:
                self._exchange_key(False)
            except Exception:
                self._register()
        else:
            self._register()
        if saved.get("device") != self.device or saved.get("uin") != self.uin:
            self.state_store.save(_DATA_FILE, {"device": self.device, "uin": self.uin})
        self._roundtrip("/api_v2", common.aes_ecb_encrypt(self._key(), b""), CMD_NOTIFY, "1", "")

    def _exchange_key(self, need_uin: bool) -> None:
        secret, public = _PointOps.keypair()
        req = PBuf().s(1, public).s(2, public)
        if need_uin:
            req = req.v(3, 1)
        req = req.s(4, self.device)
        if not need_uin:
            req = req.v(5, int(self.uin) if self.uin.isdigit() else 0)
        req = req.s(7, "").s(8, DEVICE_MODEL).s(9, "")
        body = self._request("/oauth_pubkey_v2", common.aes_ecb_encrypt(BOOT_KEY, bytes(req.data)), CMD_DH, "")
        fields = common.pb_parse(common.aes_ecb_decrypt(BOOT_KEY, body))
        server = common.pb_string(fields, 2)
        token = common.pb_string(fields, 4)
        if not server or (need_uin and not token):
            raise RuntimeError("WeType key exchange incomplete")
        self.session_key = _PointOps.shared_x(secret, server).encode("ascii")
        self.server_public = server
        self.uin_token = token

    def _register(self) -> None:
        self.uin = "0"
        body = "MAC" + "0" * (17 - len(DEVICE_MODEL)) + DEVICE_MODEL + common.rand_lower(12)
        self.device = body + _md5_upper((body + SIGN_KEY).encode("ascii"))
        self._exchange_key(True)
        req = PBuf().s(1, self.device).s(2, self.server_public).s(4, self.uin_token)
        reply = self._request(
            "/gen_uin_v2",
            common.aes_ecb_encrypt(self._key(), bytes(req.data)),
            CMD_UIN,
            self.uin_token,
        )
        issued = common.pb_varint(common.pb_parse(common.aes_ecb_decrypt(self._key(), reply)), 2)
        if not issued:
            raise RuntimeError("WeType failed to issue UIN")
        self.uin = str(issued)

    def voice(self, inner: bytes) -> tuple[str, str]:
        outer = PBuf().b(1, inner)
        body = common.aes_ecb_encrypt(self._key(), common.snappy_compress(bytes(outer.data)))
        reply = self._roundtrip("/api_v2", body, CMD_VOICE, "2", "")
        if reply["status"] != 200 or not reply["body"]:
            raise RuntimeError(f"WeType voice request failed (status={reply['status']})")
        plain = common.aes_ecb_decrypt(self._key(), reply["body"])
        compress = reply["headers"].get("Kb-CompressionType") or reply["headers"].get("CompressionType")
        if compress == "2":
            plain = common.snappy_decompress(plain)
        top = common.pb_parse(plain)
        payload = common.pb_bytes(top, 1)
        fields = common.pb_parse(payload if payload is not None else plain)
        return common.pb_string(fields, 4), common.pb_string(fields, 14)

    def _request(self, path: str, body: bytes, cmd: int, token: str) -> bytes:
        reply = self._roundtrip(path, body, cmd, "1", token)
        if reply["status"] != 200 or not reply["body"]:
            raise RuntimeError(f"WeType {path} failed (status={reply['status']})")
        return reply["body"]

    def _roundtrip(self, path: str, body: bytes, cmd: int, compress: str, token: str) -> dict[str, Any]:
        assert self.ws is not None
        dh = cmd == CMD_DH
        gen_uin = cmd == CMD_UIN
        if not (dh or gen_uin):
            self.task += 1
        task_id = cmd if (dh or gen_uin) else self.task
        trace = common.rand_lower(16)
        digest = _md5_upper(body)
        ts = str(now_ms())
        if dh:
            signed = [OS_TYPE, VERSION, PLATFORM, ts, digest, trace, str(cmd)]
        elif gen_uin:
            signed = [OS_TYPE, VERSION, PLATFORM, ts, digest, token, trace, str(cmd)]
        else:
            signed = [
                OS_TYPE,
                VERSION,
                PLATFORM,
                str(cmd),
                "0",
                ts,
                digest,
                self.uin,
                trace,
                str(task_id),
            ]
        sign = hashlib.sha256(("".join(signed) + SIGN_KEY).encode("utf-8")).hexdigest().upper()

        headers: list[tuple[str, str]] = []
        if token:
            headers.append(("Kb-GenUinToken", token))
        headers.append(("Kb-Uin", self.uin))
        if dh or gen_uin:
            headers.append(("Kb-DeviceCodeRestrictionV2", "1"))
        if not dh:
            if self.session_key:
                headers.append(("Kb-SharedKeySuffix", self.session_key[-4:].decode("ascii")))
            headers.append(("Kb-CmdId", str(cmd)))
            headers.append(("Kb-SubCmdId", "0"))
        headers += [
            ("Kb-OsType", OS_TYPE),
            ("Kb-Version", VERSION),
            ("Kb-SystemVersion", "27.0.0"),
            ("Kb-PackageType", "3"),
            ("Use_DebugNet", "0"),
            ("Kb-TimeStamp", ts),
            ("Kb-BodyMd5", digest),
            ("Kb-TraceId", trace),
            ("Kb-TaskId", str(task_id)),
            ("Kb-Scene", "2"),
            ("Kb-Sign", sign),
            ("Content-Length", str(len(body))),
            ("Kb-CompressionType", compress),
            ("Content-Type", "application/octet-stream"),
            ("HOST", HOST),
        ]
        http = PBuf().s(1, "POST").s(3, path).s(4, "")
        for key, value in headers:
            http = http.kv(5, key, value)
        http = http.b(6, body)
        frame = PBuf().v(1, 0).v(2, 0).v(3, task_id).m(5, http)
        self.ws.send_binary(bytes(frame.data))
        raw = self.ws.recv(min(15.0, self.timeout))
        top = common.pb_parse(raw)
        payload = common.pb_bytes(top, 4)
        fields = common.pb_parse(payload) if payload is not None else []
        reply_headers: dict[str, str] = {}
        for field, value in fields:
            if field == 5 or not isinstance(value, (bytes, bytearray)):
                continue
            try:
                kv = common.pb_parse(bytes(value))
            except ValueError:
                continue
            if (
                len(kv) >= 2
                and isinstance(kv[0][1], (bytes, bytearray))
                and isinstance(kv[1][1], (bytes, bytearray))
            ):
                reply_headers[kv[0][1].decode("utf-8", "replace")] = kv[1][1].decode("utf-8", "replace")
        return {
            "status": common.pb_varint(fields, 2) or 0,
            "headers": reply_headers,
            "body": common.pb_bytes(fields, 5) or b"",
        }

    def close(self) -> None:
        if self.ws is not None:
            self.ws.close()
            self.ws = None


class WeTypeProvider(BaseASRProvider):
    name = "wetype"
    label = "微信输入法 (WeType)"
    description = "Tencent WeType IME cloud ASR via encrypted WSS + Opus (zero-config)"
    requires_opus = True
    supports_streaming = True

    def __init__(self, state_store: StateStore) -> None:
        self.state_store = state_store

    def is_available(self) -> tuple[bool, str | None]:
        if common.find_libopus() is None:
            return False, "Missing libopus (install via 'brew install opus' or 'apt install libopus0')"
        return True, None

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        t0 = time.monotonic()
        client = _WeTypeClient(self.state_store, timeout=timeout)
        client.open()
        voice_id = uuid.uuid4().hex
        seq = 0
        total_sent = 0
        raw_text = ""
        polished_text = ""

        def voice_packet(payload: bytes | None, pkt_seq: int, is_end: bool) -> bytes:
            inner = PBuf().s(2, voice_id)
            if payload:
                inner = inner.b(4, payload)
            inner = inner.v(5, 5)
            if is_end:
                inner = inner.v(6, 1)
            inner = inner.v(7, pkt_seq)
            if total_sent > 0:
                inner = inner.v(11, total_sent)
            inner = inner.v(22, 1).v(23, 1).v(24, 1)
            return bytes(inner.data)

        def upload(packets: list[bytes], is_end: bool) -> None:
            nonlocal seq, total_sent, raw_text, polished_text
            seq += 1
            framed = bytearray()
            if seq == 1:
                framed += b"#!OPUS_RAW_V1"
                framed += b"\x02\x01\x00"
            for pkt in packets:
                framed += len(pkt).to_bytes(2, "little")
                framed += pkt
            total_sent += len(framed)
            t, p = client.voice(voice_packet(bytes(framed), seq, is_end))
            if t:
                raw_text = t
            if p:
                polished_text = p

        try:
            padded = (b"\0" * LEAD) + pcm_bytes
            packets: list[bytes] = []
            with common.OpusEncoder(64000, 9, sample_rate=sample_rate) as encoder:
                for offset in range(0, len(padded), FRAME_BYTES):
                    frame = padded[offset : offset + FRAME_BYTES]
                    if len(frame) < FRAME_BYTES:
                        frame = frame.ljust(FRAME_BYTES, b"\0")
                    packets.append(encoder.encode(frame))
                    if len(packets) >= PACKETS_PER_REQUEST:
                        upload(packets, False)
                        packets = []
            upload(packets, True)

            for _ in range(8):
                if polished_text or (time.monotonic() - t0) > timeout:
                    break
                time.sleep(0.25)
                t, p = client.voice(voice_packet(None, 0, True))
                if t:
                    raw_text = t
                if p:
                    polished_text = p
        finally:
            client.close()

        final_text = (polished_text or raw_text).strip()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(
            text=final_text,
            raw_text=raw_text.strip() if raw_text else None,
            provider=self.name,
            latency_ms=latency_ms,
        )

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
        client = _WeTypeClient(self.state_store, timeout=timeout)
        voice_id = uuid.uuid4().hex
        seq = 0
        total_sent = 0
        raw_text = ""
        polished_text = ""
        last_emitted = ""

        def maybe_emit() -> None:
            nonlocal last_emitted
            text = (polished_text or raw_text).strip()
            if text and text != last_emitted and not cancel.is_set():
                last_emitted = text
                try:
                    on_partial(text)
                except Exception:
                    pass

        def voice_packet(payload: bytes | None, pkt_seq: int, is_end: bool) -> bytes:
            inner = PBuf().s(2, voice_id)
            if payload:
                inner = inner.b(4, payload)
            inner = inner.v(5, 5)
            if is_end:
                inner = inner.v(6, 1)
            inner = inner.v(7, pkt_seq)
            if total_sent > 0:
                inner = inner.v(11, total_sent)
            inner = inner.v(22, 1).v(23, 1).v(24, 1)
            return bytes(inner.data)

        def upload(packets: list[bytes], is_end: bool) -> None:
            nonlocal seq, total_sent, raw_text, polished_text
            seq += 1
            framed = bytearray()
            if seq == 1:
                framed += b"#!OPUS_RAW_V1"
                framed += b"\x02\x01\x00"
            for pkt in packets:
                framed += len(pkt).to_bytes(2, "little")
                framed += pkt
            total_sent += len(framed)
            t, p = client.voice(voice_packet(bytes(framed), seq, is_end))
            if t:
                raw_text = t
            if p:
                polished_text = p
            maybe_emit()

        eof = False
        clean_finish = False
        try:
            client.open()
            buf = bytearray()
            packets: list[bytes] = []
            lead_prepended = False
            with common.OpusEncoder(64000, 9, sample_rate=sample_rate) as encoder:
                while not cancel.is_set():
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
                    while len(buf) >= FRAME_BYTES and not cancel.is_set():
                        frame = bytes(buf[:FRAME_BYTES])
                        del buf[:FRAME_BYTES]
                        packets.append(encoder.encode(frame))
                        if len(packets) >= PACKETS_PER_REQUEST:
                            upload(packets, False)
                            packets = []

                if eof and not cancel.is_set():
                    if not lead_prepended:
                        clean_finish = True
                    else:
                        while buf and not cancel.is_set():
                            frame = bytes(buf[:FRAME_BYTES])
                            del buf[:FRAME_BYTES]
                            if len(frame) < FRAME_BYTES:
                                frame = frame.ljust(FRAME_BYTES, b"\0")
                            packets.append(encoder.encode(frame))
                            if len(packets) >= PACKETS_PER_REQUEST:
                                upload(packets, False)
                                packets = []
                        if not cancel.is_set():
                            upload(packets, True)
                            clean_finish = True

            if eof and lead_prepended and not cancel.is_set():
                poll_deadline = time.monotonic() + min(6.0, max(2.0, timeout))
                for _ in range(8):
                    if polished_text or cancel.is_set() or time.monotonic() > poll_deadline:
                        break
                    if cancel.wait(0.25):
                        break
                    t, p = client.voice(voice_packet(None, 0, True))
                    if t:
                        raw_text = t
                    if p:
                        polished_text = p
                    maybe_emit()
        except Exception:
            if cancel.is_set():
                return ASRResult(text="", provider=self.name, latency_ms=0)
            raise
        finally:
            client.close()

        if cancel.is_set():
            return ASRResult(text="", provider=self.name, latency_ms=0)

        if not eof or not clean_finish:
            raise RuntimeError(f"{self.name} stream ended before EOF")

        final_text = (polished_text or raw_text).strip()
        latency_ms = int((time.monotonic() - (finish_t0 if finish_t0 is not None else t0)) * 1000)
        return ASRResult(
            text=final_text,
            raw_text=raw_text.strip() if raw_text else None,
            provider=self.name,
            latency_ms=latency_ms,
        )
