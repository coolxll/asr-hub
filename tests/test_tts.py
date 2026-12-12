"""Unit tests for the modular TTS subsystem, OpenAI /v1/audio/speech, toggles, and CLI."""

from __future__ import annotations

import base64
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_hub.cli import build_parser
from asr_hub.config import AppConfig, ConfigManager, MiMoTTSConfig, OpenAITTSConfig, TTSConfig
from asr_hub.server import create_app
from asr_hub.tts.base import MEDIA_TYPES, BaseTTSProvider, TTSResult, TTSVoice, split_text_for_tts
from asr_hub.tts.local_sherpa import LocalSherpaTTSProvider
from asr_hub.tts.mimo import MiMoTTSProvider
from asr_hub.tts.registry import OPENAI_VOICE_ALIASES, TTSRegistry


class _FakeTTSProvider(BaseTTSProvider):
    def __init__(
        self,
        name: str,
        *,
        fail: bool = False,
        voices: list[TTSVoice] | None = None,
    ) -> None:
        self.name = name
        self.label = f"Fake {name}"
        self.description = "Fake TTS test provider"
        self.kind = "cloud"
        self._fail = fail
        self._voices = voices or [
            TTSVoice(
                id=f"{name}-zh",
                name=f"{name} 中文",
                provider=name,
                language="zh-CN",
                gender="female",
                description="Fake Chinese voice",
            ),
            TTSVoice(
                id=f"{name}-en",
                name=f"{name} English",
                provider=name,
                language="en-US",
                gender="male",
                description="Fake English voice",
            ),
        ]

    async def list_voices(self) -> list[TTSVoice]:
        return list(self._voices)

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> TTSResult:
        if self._fail:
            raise RuntimeError(f"{self.name} synthesis boom")
        chosen = voice or self._voices[0].id
        payload = f"FAKE:{self.name}:{chosen}:{speed:.2f}:{text}".encode("utf-8")
        return TTSResult(
            audio_bytes=payload,
            media_type=MEDIA_TYPES[response_format],
            format=response_format,
            provider=self.name,
            voice=chosen,
            latency_ms=15,
        )


def _build_tts_client(
    tmp_path: Path,
    *,
    enable_asr: bool = True,
    enable_tts: bool = True,
    default_provider: str = "edge",
    enabled_providers: list[str] | None = None,
) -> TestClient:
    cfg = AppConfig(
        enable_asr=enable_asr,
        enable_tts=enable_tts,
        state_dir=str(tmp_path / "state"),
        tts=TTSConfig(
            default_provider=default_provider,
            enabled_providers=enabled_providers or ["fail_tts", "edge", "ok_tts"],
            openai_compat=OpenAITTSConfig(
                enabled=False,
                base_url="https://api.example.com/v1",
                api_key="sk-ttssecret9876",
            ),
            mimo=MiMoTTSConfig(
                enabled=False,
                base_url="https://token-plan-cn.xiaomimimo.com/v1",
                api_key="tp-mimosecret4321",
            ),
        ),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    tts_reg = TTSRegistry(cfg)
    tts_reg.register(_FakeTTSProvider("fail_tts", fail=True))
    tts_reg.register(
        _FakeTTSProvider(
            "edge",
            voices=[
                TTSVoice(
                    id="zh-CN-XiaoxiaoNeural",
                    name="晓晓",
                    provider="edge",
                    language="zh-CN",
                    gender="female",
                ),
                TTSVoice(
                    id="en-US-AriaNeural",
                    name="Aria",
                    provider="edge",
                    language="en-US",
                    gender="female",
                ),
            ],
        )
    )
    tts_reg.register(_FakeTTSProvider("ok_tts"))
    app = create_app(config_manager=mgr, tts_registry=tts_reg)
    return TestClient(app)


def test_openai_voice_alias_mapping() -> None:
    cfg = AppConfig()
    reg = TTSRegistry(cfg)
    expected = {
        "alloy": "zh-CN-XiaoxiaoNeural",
        "echo": "zh-CN-YunxiNeural",
        "onyx": "zh-CN-YunjianNeural",
        "nova": "zh-CN-XiaoyiNeural",
        "shimmer": "zh-CN-YunxiaNeural",
        "fable": "zh-CN-YunyangNeural",
    }
    assert OPENAI_VOICE_ALIASES == expected
    for alias, target in expected.items():
        assert reg.resolve_voice(alias, "edge") == target
    # Non-edge provider receives None so it picks its own native default
    assert reg.resolve_voice("alloy", "baidu_tts") is None
    # OpenAI compat preserves alias verbatim
    assert reg.resolve_voice("alloy", "openai_compat_tts") == "alloy"


def test_openai_audio_speech_endpoint(tmp_path: Path) -> None:
    client = _build_tts_client(tmp_path, default_provider="edge")

    r = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "input": "你好，世界",
            "voice": "echo",
            "response_format": "mp3",
            "speed": 1.25,
        },
    )
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/mpeg"
    assert r.headers["x-tts-provider"] == "edge"
    assert r.headers["x-tts-voice"] == "zh-CN-YunxiNeural"
    assert b"FAKE:edge:zh-CN-YunxiNeural:1.25:" in r.content

    # Explicit wav format + provider passed via model field
    r_wav = client.post(
        "/v1/audio/speech",
        json={
            "model": "ok_tts",
            "input": "hello",
            "voice": "ok_tts-en",
            "response_format": "wav",
        },
    )
    assert r_wav.status_code == 200
    assert r_wav.headers["content-type"] == "audio/wav"
    assert r_wav.headers["x-tts-provider"] == "ok_tts"


def test_tts_providers_and_voices_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
        if name == "sherpa_onnx":
            return None
        return real_find_spec(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    client = _build_tts_client(tmp_path)

    r_prov = client.get("/api/tts/providers")
    assert r_prov.status_code == 200
    body = r_prov.json()
    by_name = {p["name"]: p for p in body["providers"]}
    assert by_name["edge"]["available"] is True
    assert by_name["local_sherpa_tts"]["available"] is False
    assert "sherpa-onnx" in (by_name["local_sherpa_tts"]["unavailable_reason"] or "")

    # Direct call to unavailable local_sherpa_tts raises clear error
    sherpa = LocalSherpaTTSProvider(TTSConfig())
    ok, reason = sherpa.is_available()
    assert ok is False and reason is not None

    # Filter voices by provider and lang
    r_v = client.get("/api/tts/voices", params={"provider": "edge", "lang": "zh"})
    assert r_v.status_code == 200
    voices = r_v.json()["voices"]
    assert len(voices) == 1
    assert voices[0]["id"] == "zh-CN-XiaoxiaoNeural"


def test_tts_synthesize_auto_fallback_and_base64(tmp_path: Path) -> None:
    client = _build_tts_client(tmp_path, default_provider="auto")

    # fail_tts fails -> falls back to edge
    r = client.post(
        "/api/tts/synthesize",
        json={
            "text": "测试自动容灾",
            "provider": "auto",
            "voice": "alloy",
            "response_format": "mp3",
            "return_base64": True,
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert data["provider"] == "edge"
    assert data["voice"] == "zh-CN-XiaoxiaoNeural"
    assert len(data["fallback_attempts"]) == 1
    assert data["fallback_attempts"][0]["provider"] == "fail_tts"
    decoded = base64.b64decode(data["audio_base64"])
    assert b"FAKE:edge:zh-CN-XiaoxiaoNeural" in decoded

    # Validation errors
    assert (
        client.post("/api/tts/synthesize", json={"text": "   "}).status_code == 400
    )
    assert (
        client.post(
            "/api/tts/synthesize", json={"text": "hi", "response_format": "ogg_bad"}
        ).status_code
        == 400
    )


def test_module_toggles_no_tts_and_no_asr(tmp_path: Path) -> None:
    # TTS disabled
    no_tts = _build_tts_client(tmp_path / "t1", enable_asr=True, enable_tts=False)
    h1 = no_tts.get("/health").json()
    assert h1["asr_enabled"] is True
    assert h1["tts_enabled"] is False
    assert no_tts.get("/api/tts/providers").status_code == 404
    assert no_tts.get("/api/tts/voices").status_code == 404
    assert (
        no_tts.post("/v1/audio/speech", json={"input": "hello"}).status_code == 404
    )
    assert no_tts.get("/api/providers").status_code == 200

    # ASR disabled (TTS-only mode)
    no_asr = _build_tts_client(tmp_path / "t2", enable_asr=False, enable_tts=True)
    h2 = no_asr.get("/health").json()
    assert h2["asr_enabled"] is False
    assert h2["tts_enabled"] is True
    assert no_asr.get("/api/providers").status_code == 404
    assert no_asr.get("/api/tts/providers").status_code == 200


def test_tts_config_secret_masking_and_cli_flags(tmp_path: Path) -> None:
    client = _build_tts_client(tmp_path)
    cfg = client.get("/api/config").json()
    assert cfg["tts"]["openai_compat"]["api_key"] == "sk-***9876"
    assert cfg["tts"]["mimo"]["api_key"] == "tp***4321"
    assert "ttssecret" not in str(cfg)
    assert "mimosecret" not in str(cfg)

    parser = build_parser()
    serve_args = parser.parse_args(["serve", "--no-asr", "--no-tts", "--no-ui"])
    assert serve_args.no_asr is True
    assert serve_args.no_tts is True
    assert serve_args.no_ui is True

    speak_args = parser.parse_args(
        ["speak", "你好", "-o", "out.wav", "--provider", "edge", "--voice", "zh-CN-YunxiNeural", "--speed", "1.2"]
    )
    assert speak_args.command == "speak"
    assert speak_args.text == "你好"
    assert speak_args.output == "out.wav"
    assert speak_args.provider == "edge"
    assert speak_args.voice == "zh-CN-YunxiNeural"
    assert speak_args.speed == 1.2


def test_split_text_for_tts() -> None:
    long_text = "第一句话用来测试切分。" * 30
    chunks = split_text_for_tts(long_text, max_chars=80)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    assert "".join(chunks) == long_text


def test_mimo_tts_registry_routing_and_aliases() -> None:
    cfg = AppConfig()
    reg = TTSRegistry(cfg)
    assert reg.resolve_provider_from_model("mimo-v2.5-tts") == "mimo_tts"
    assert reg.resolve_provider_from_model("mimo-v2.5-tts-voicedesign") == "mimo_tts"
    assert reg.resolve_provider_from_model("mimo_tts") == "mimo_tts"
    assert reg.resolve_voice("alloy", "mimo_tts") == "mimo_default"
    assert reg.resolve_voice("nova", "mimo_tts") == "茉莉"
    assert reg.resolve_voice("冰糖", "mimo_tts") == "冰糖"
    assert reg.resolve_voice("", "mimo_tts") == "mimo_default"


@pytest.mark.asyncio
async def test_mimo_tts_provider_synthesize_and_availability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disabled = MiMoTTSProvider(MiMoTTSConfig(enabled=False, api_key="tp-test1234"))
    ok, reason = disabled.is_available()
    assert ok is False and reason is not None

    no_key = MiMoTTSProvider(MiMoTTSConfig(enabled=True, api_key=""))
    ok2, reason2 = no_key.is_available()
    assert ok2 is False and reason2 is not None

    key_file = tmp_path / "mimo.tts"
    key_file.write_text("# comment\nsk-filekey8888\n", encoding="utf-8")
    from_file = MiMoTTSProvider(
        MiMoTTSConfig(enabled=True, api_key="", api_key_file=str(key_file))
    )
    assert from_file.is_available() == (True, None)
    assert from_file._resolve_api_key() == "sk-filekey8888"

    captured: dict[str, object] = {}
    fake_mp3 = b"ID3-FAKE-MIMO-MP3-BYTES"

    class _FakeResp:
        status_code = 200
        reason_phrase = "OK"
        text = ""

        def json(self) -> dict[str, object]:
            return {
                "id": "chatcmpl-mimo-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "audio": {
                                "id": "aud-1",
                                "data": base64.b64encode(fake_mp3).decode("ascii"),
                            },
                        },
                    }
                ],
            }

    class _FakeAsyncClient:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, object]) -> _FakeResp:
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _FakeResp()

    import asr_hub.tts.mimo as mimo_mod

    monkeypatch.setattr(mimo_mod.httpx, "AsyncClient", _FakeAsyncClient)

    prov = MiMoTTSProvider(
        MiMoTTSConfig(
            enabled=True,
            base_url="https://token-plan-cn.xiaomimimo.com/v1",
            api_key="tp-testkey9999",
            model="mimo-v2.5-tts",
            style_prompt="温柔播报",
        )
    )
    assert prov.is_available() == (True, None)

    res = await prov.synthesize("你好，小米语音", voice="茉莉", speed=1.2, response_format="mp3")
    assert res.audio_bytes == fake_mp3
    assert res.media_type == "audio/mpeg"
    assert res.provider == "mimo_tts"
    assert res.voice == "茉莉"
    assert captured["url"] == "https://token-plan-cn.xiaomimimo.com/v1/chat/completions"
    assert captured["headers"] == {
        "Content-Type": "application/json",
        "Authorization": "Bearer tp-testkey9999",
    }
    assert captured["json"] == {
        "model": "mimo-v2.5-tts",
        "messages": [
            {"role": "user", "content": "温柔播报；语速约 1.20x"},
            {"role": "assistant", "content": "你好，小米语音"},
        ],
        "audio": {"format": "mp3", "voice": "茉莉"},
    }


def test_new_tts_providers_registered_and_sync_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
        if name == "kokoro_onnx":
            return None
        return real_find_spec(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    client = _build_tts_client(tmp_path)

    r = client.get("/api/tts/providers")
    assert r.status_code == 200
    by_name = {p["name"]: p for p in r.json()["providers"]}
    assert "local_kokoro_tts" in by_name
    assert "minimax_tts" in by_name
    assert "volcengine_tts" in by_name
    assert by_name["local_kokoro_tts"]["available"] is False
    assert "local-kokoro" in (by_name["local_kokoro_tts"]["install_hint"] or "")
    assert by_name["minimax_tts"]["available"] is False
    assert by_name["volcengine_tts"]["available"] is False

    # Updating config via PUT /api/config syncs minimax & volcengine TTS availability and masks secrets
    r_put = client.put(
        "/api/config",
        json={
            "tts": {
                "minimax": {
                    "enabled": True,
                    "api_key": "mm-livekey1234",
                    "group_id": "grp-99",
                },
                "volcengine": {
                    "enabled": True,
                    "app_id": "volc-app-1",
                    "access_token": "vt-livekey5678",
                },
            }
        },
    )
    assert r_put.status_code == 200
    put_body = r_put.json()
    assert put_body["tts"]["minimax"]["api_key"] == "mm***1234"
    assert put_body["tts"]["volcengine"]["access_token"] == "vt***5678"
    assert "livekey" not in r_put.text

    r_after = client.get("/api/tts/providers")
    after_by_name = {p["name"]: p for p in r_after.json()["providers"]}
    assert after_by_name["minimax_tts"]["available"] is True
    assert after_by_name["volcengine_tts"]["available"] is True

