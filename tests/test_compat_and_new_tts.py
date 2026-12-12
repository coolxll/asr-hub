"""Unit tests for enhanced OpenAICompatASRProvider and Kokoro/MiniMax/Volcengine TTS providers."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import sys
import types
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from asr_hub.config import (
    LocalKokoroTTSConfig,
    MiniMaxTTSConfig,
    OpenAIASRConfig,
    OpenAIASREndpointConfig,
    VolcengineTTSConfig,
)
from asr_hub.providers.openai_compat import OpenAICompatASRProvider
from asr_hub.tts.kokoro import (
    KOKORO_PRESET_VOICES,
    LocalKokoroTTSProvider,
    _VOICE_PREFIX_LANG,
    _VOICE_PREFIX_META,
    _infer_lang,
)
from asr_hub.tts.minimax import MINIMAX_TTS_VOICES, MiniMaxTTSProvider
from asr_hub.tts.volcengine import VOLCENGINE_TTS_VOICES, VolcengineTTSProvider


# ---------------------------------------------------------------------------
# OpenAICompatASRProvider tests
# ---------------------------------------------------------------------------


def test_openai_compat_asr_backward_compat_and_named_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class FakeResponse:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"text": "  hello from mock asr  "}

    class FakeClient:
        def __init__(self, timeout: float = 60.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> FakeClient:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            files: dict[str, Any],
            data: dict[str, str],
        ) -> FakeResponse:
            captured.append(
                {
                    "url": url,
                    "headers": dict(headers),
                    "files": files,
                    "data": dict(data),
                    "timeout": self.timeout,
                }
            )
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", FakeClient)

    # 1. Default backward-compatible constructor with OpenAIASRConfig
    default_cfg = OpenAIASRConfig(
        enabled=True,
        base_url="https://api.example.com/v1/",
        api_key="sk-test-default",
        model="whisper-1",
        language="zh",
        prompt="Transcribe technical terms.",
        timeout_seconds=30.0,
    )
    default_prov = OpenAICompatASRProvider(default_cfg, glossary_prompt="FastAPI, Kokoro")
    assert default_prov.name == "openai_compat"
    assert default_prov.label == "OpenAI-Compatible ASR"
    assert default_prov.is_available() == (True, None)

    pcm = b"\x00\x00" * 1600
    res = default_prov.transcribe(pcm, sample_rate=16000, timeout=45.0)
    assert res.text == "hello from mock asr"
    assert res.provider == "openai_compat"
    assert captured[-1]["url"] == "https://api.example.com/v1/audio/transcriptions"
    assert captured[-1]["headers"]["Authorization"] == "Bearer sk-test-default"
    assert captured[-1]["data"]["model"] == "whisper-1"
    assert captured[-1]["data"]["language"] == "zh"
    assert captured[-1]["data"]["prompt"] == "Transcribe technical terms.\nFastAPI, Kokoro"
    assert captured[-1]["timeout"] == 30.0

    # 2. Named OpenAIASREndpointConfig with full /audio/transcriptions URL & glossary only
    groq_cfg = OpenAIASREndpointConfig(
        name="groq",
        label="Groq Whisper Turbo",
        enabled=True,
        base_url="https://api.groq.com/openai/v1/audio/transcriptions",
        api_key="gsk-test-groq",
        model="whisper-large-v3-turbo",
        language="",
        prompt="",
        timeout_seconds=20.0,
    )
    groq_prov = OpenAICompatASRProvider(
        groq_cfg,
        name="openai_compat:groq",
        glossary_prompt="Sherpa-ONNX, Deepgram",
    )
    assert groq_prov.name == "openai_compat:groq"
    assert groq_prov.label == "Groq Whisper Turbo"
    assert groq_prov.is_available() == (True, None)

    res2 = groq_prov.transcribe(pcm, sample_rate=16000, timeout=45.0)
    assert res2.provider == "openai_compat:groq"
    assert captured[-1]["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert captured[-1]["headers"]["Authorization"] == "Bearer gsk-test-groq"
    assert "language" not in captured[-1]["data"]
    assert captured[-1]["data"]["prompt"] == "Sherpa-ONNX, Deepgram"

    # 3. Explicit label override and unavailable checks
    disabled_prov = OpenAICompatASRProvider(
        OpenAIASREndpointConfig(name="zhipu", enabled=False, base_url="https://open.bigmodel.cn/api/paas/v4"),
        name="openai_compat:zhipu",
        label="Zhipu GLM-ASR",
    )
    assert disabled_prov.label == "Zhipu GLM-ASR"
    ok, reason = disabled_prov.is_available()
    assert ok is False
    assert reason and "openai_compat:zhipu" in reason

    no_url_prov = OpenAICompatASRProvider(
        OpenAIASRConfig(enabled=True, base_url=""),
    )
    ok2, reason2 = no_url_prov.is_available()
    assert ok2 is False
    assert reason2 and "base_url" in reason2


# ---------------------------------------------------------------------------
# LocalKokoroTTSProvider tests
# ---------------------------------------------------------------------------


def test_local_kokoro_tts_availability_and_lazy_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "kokoro_onnx" not in sys.modules

    # Disabled
    prov_disabled = LocalKokoroTTSProvider(LocalKokoroTTSConfig(enabled=False))
    ok, reason = prov_disabled.is_available()
    assert ok is False
    assert reason is not None

    # Enabled but kokoro_onnx missing
    real_find_spec = importlib.util.find_spec

    def fake_find_spec_missing(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kokoro_onnx":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec_missing)
    prov_missing_pkg = LocalKokoroTTSProvider(
        LocalKokoroTTSConfig(enabled=True, model_path="/nope.onnx", voices_path="/nope.bin")
    )
    ok, reason = prov_missing_pkg.is_available()
    assert ok is False
    assert reason and "local-kokoro" in reason

    # Package present, missing files
    def fake_find_spec_present(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kokoro_onnx":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec_present)
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"

    prov_missing_model = LocalKokoroTTSProvider(
        LocalKokoroTTSConfig(enabled=True, model_path=str(model_file), voices_path=str(voices_file))
    )
    ok, reason = prov_missing_model.is_available()
    assert ok is False
    assert reason and "model_path" in reason

    model_file.write_bytes(b"fake-onnx")
    ok, reason = prov_missing_model.is_available()
    assert ok is False
    assert reason and "voices_path" in reason

    voices_file.write_bytes(b"fake-voices")
    assert prov_missing_model.is_available() == (True, None)


def test_local_kokoro_tts_synthesize_and_list_voices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "kokoro-v1.0.onnx"
    voices_file = tmp_path / "voices-v1.0.bin"
    model_file.write_bytes(b"fake-onnx")
    voices_file.write_bytes(b"fake-voices")

    calls: list[dict[str, Any]] = []

    class FakeKokoro:
        def __init__(self, m_path: str, v_path: str) -> None:
            self.m_path = m_path
            self.v_path = v_path

        def get_voices(self) -> list[str]:
            return ["zf_xiaobei", "af_heart", "zm_custom_speaker"]

        def create(
            self, text: str, voice: str, speed: float = 1.0, lang: str = "cmn"
        ) -> tuple[list[float], int]:
            calls.append({"text": text, "voice": voice, "speed": speed, "lang": lang})
            # 100 samples of gentle ramp in [-1, 1]
            samples = [((i % 20) - 10) / 20.0 for i in range(100)]
            return samples, 24000

    fake_mod = types.ModuleType("kokoro_onnx")
    fake_mod.Kokoro = FakeKokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_mod)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kokoro_onnx":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    cfg = LocalKokoroTTSConfig(
        enabled=True,
        model_path=str(model_file),
        voices_path=str(voices_file),
        default_voice="zf_xiaobei",
        lang="cmn",
        speed=1.1,
    )
    prov = LocalKokoroTTSProvider(cfg)
    assert prov.name == "local_kokoro_tts"
    assert prov.kind == "local"
    assert prov.install_hint == "uv sync --extra local-kokoro"

    voices = asyncio.run(prov.list_voices())
    voice_ids = [v.id for v in voices]
    assert voice_ids == ["zf_xiaobei", "af_heart", "zm_custom_speaker"]
    assert voices[2].language == "zh-CN"
    assert voices[2].gender == "male"

    res = asyncio.run(prov.synthesize("你好世界", voice=None, speed=1.0, response_format="wav"))
    assert res.provider == "local_kokoro_tts"
    assert res.voice == "zf_xiaobei"
    assert res.format == "wav"
    assert res.media_type == "audio/wav"
    assert calls[-1] == {"text": "你好世界", "voice": "zf_xiaobei", "speed": 1.1, "lang": "cmn"}

    # Verify valid WAV header and 100 frames at 24kHz mono 16-bit
    with wave.open(io.BytesIO(res.audio_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 100

    # Fallback preset voices when unavailable
    unavailable_prov = LocalKokoroTTSProvider(LocalKokoroTTSConfig(enabled=False))
    preset_voices = asyncio.run(unavailable_prov.list_voices())
    assert len(preset_voices) == len(KOKORO_PRESET_VOICES)


def test_local_kokoro_tts_v11_zh_voice_fallback_validation_and_g2p(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_file = tmp_path / "kokoro-v1.1-zh.onnx"
    voices_file = tmp_path / "voices-v1.1-zh.bin"
    model_file.write_bytes(b"fake-onnx")
    voices_file.write_bytes(b"fake-voices")

    calls: list[dict[str, Any]] = []
    g2p_calls: list[tuple[str, str | None]] = []

    class FakeKokoroV11:
        def __init__(self, m_path: str, v_path: str) -> None:
            self.m_path = m_path
            self.v_path = v_path

        def get_voices(self) -> list[str]:
            return ["af_maple", "zf_001", "zm_010"]

        def create(
            self,
            text: str,
            voice: str,
            speed: float = 1.0,
            lang: str = "en-us",
            is_phonemes: bool = False,
        ) -> tuple[list[float], int]:
            calls.append(
                {
                    "text": text,
                    "voice": voice,
                    "speed": speed,
                    "lang": lang,
                    "is_phonemes": is_phonemes,
                }
            )
            return [0.0, 0.25, -0.25, 0.0], 24000

    fake_kokoro_mod = types.ModuleType("kokoro_onnx")
    fake_kokoro_mod.Kokoro = FakeKokoroV11  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_kokoro_mod)

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kokoro_onnx":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    # 1. Without misaki: v1.1-zh synthesis raises explicit RuntimeError with install hint
    monkeypatch.setitem(sys.modules, "misaki", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "misaki.zh", None)  # type: ignore[arg-type]

    cfg = LocalKokoroTTSConfig(
        enabled=True,
        model_path=str(model_file),
        voices_path=str(voices_file),
        default_voice="zf_xiaobei",
        lang="cmn",
        speed=1.0,
    )
    prov = LocalKokoroTTSProvider(cfg)
    with pytest.raises(RuntimeError, match=r"misaki\[zh\].*uv sync --extra local-kokoro"):
        asyncio.run(prov.synthesize("你好世界", voice=None, response_format="wav"))

    # 2. Explicit unknown voice -> raises ValueError
    with pytest.raises(ValueError, match="Unknown Kokoro voice 'zf_nonexistent'"):
        asyncio.run(prov.synthesize("测试", voice="zf_nonexistent", response_format="wav"))

    # 3. With misaki.zh.ZHG2P available:
    #    (a) omitted voice with v1.1-zh voices resolves default "zf_xiaobei" -> "zf_001"
    #        and phonemizes via ZHG2P(version="1.1") + is_phonemes=True
    class FakeZHG2P:
        def __init__(self, version: str | None = None) -> None:
            self.version = version

        def __call__(self, text: str) -> tuple[str, list[Any]]:
            g2p_calls.append((text, self.version))
            return "ni3 xau3 sɻ4 tɕjɛ4", []

    fake_misaki = types.ModuleType("misaki")
    fake_misaki_zh = types.ModuleType("misaki.zh")
    fake_misaki_zh.ZHG2P = FakeZHG2P  # type: ignore[attr-defined]
    fake_misaki.zh = fake_misaki_zh  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "misaki", fake_misaki)
    monkeypatch.setitem(sys.modules, "misaki.zh", fake_misaki_zh)

    res_fallback = asyncio.run(prov.synthesize("你好世界", voice=None, response_format="wav"))
    assert res_fallback.voice == "zf_001"
    assert g2p_calls[-1] == ("你好世界", "1.1")
    assert calls[-1]["voice"] == "zf_001"
    assert calls[-1]["text"] == "ni3 xau3 sɻ4 tɕjɛ4"
    assert calls[-1]["is_phonemes"] is True

    #    (b) explicit v1.1-zh voice also uses ZHG2P(version="1.1") + is_phonemes=True
    res_g2p = asyncio.run(prov.synthesize("你好世界", voice="zm_010", response_format="wav"))
    assert res_g2p.voice == "zm_010"
    assert calls[-1]["voice"] == "zm_010"
    assert calls[-1]["text"] == "ni3 xau3 sɻ4 tɕjɛ4"
    assert calls[-1]["is_phonemes"] is True

    # 4. Non-Chinese lang falls back to first loaded voice and skips ZHG2P (works even without misaki)
    monkeypatch.setitem(sys.modules, "misaki", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "misaki.zh", None)  # type: ignore[arg-type]
    cfg_en = LocalKokoroTTSConfig(
        enabled=True,
        model_path=str(model_file),
        voices_path=str(voices_file),
        default_voice="zf_xiaobei",
        lang="en-us",
    )
    prov_en = LocalKokoroTTSProvider(cfg_en)
    res_en = asyncio.run(prov_en.synthesize("Hello world", voice=None, response_format="wav"))
    assert res_en.voice == "af_maple"
    assert calls[-1]["text"] == "Hello world"
    assert calls[-1]["is_phonemes"] is False
    assert calls[-1]["lang"] == "en-us"


def test_local_kokoro_v10_skips_v11_g2p_v11_passes_vocab_config_and_voice_prefix_lang(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Prefix coverage alignment and default config lang=""
    assert set(_VOICE_PREFIX_LANG.keys()) == set(_VOICE_PREFIX_META.keys())
    assert LocalKokoroTTSConfig().lang == ""
    assert _infer_lang("af_heart", "cmn") == "en-us"
    assert _infer_lang("bf_emma", "cmn") == "en-gb"
    assert _infer_lang("ff_siwis", "cmn") == "fr-fr"
    assert _infer_lang("pf_dora", "cmn") == "pt-br"
    assert _infer_lang("custom_voice", "ja") == "ja"
    assert _infer_lang("custom_voice", "") == "cmn"

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "kokoro_onnx":
            return object()
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    # 1. Kokoro v1.0 with misaki installed MUST NOT call ZHG2P(version="1.1") or pass is_phonemes=True,
    #    and MUST NOT pass sibling config.json as vocab_config.
    v10_dir = tmp_path / "v10"
    v10_dir.mkdir()
    v10_model = v10_dir / "kokoro-v1.0.onnx"
    v10_voices = v10_dir / "voices-v1.0.bin"
    (v10_dir / "config.json").write_text('{"unrelated": true}', encoding="utf-8")
    v10_model.write_bytes(b"fake-v10-onnx")
    v10_voices.write_bytes(b"fake-v10-voices")

    init_calls: list[dict[str, Any]] = []
    create_calls: list[dict[str, Any]] = []
    g2p_calls: list[tuple[str, str | None]] = []

    class FakeKokoroWithVocab:
        def __init__(
            self, m_path: str, v_path: str, vocab_config: str | None = None
        ) -> None:
            init_calls.append(
                {"model": m_path, "voices": v_path, "vocab_config": vocab_config}
            )

        def get_voices(self) -> list[str]:
            return ["zf_xiaobei", "af_heart", "bf_emma", "zf_001"]

        def create(
            self,
            text: str,
            voice: str,
            speed: float = 1.0,
            lang: str = "en-us",
            is_phonemes: bool = False,
        ) -> tuple[list[float], int]:
            create_calls.append(
                {
                    "text": text,
                    "voice": voice,
                    "speed": speed,
                    "lang": lang,
                    "is_phonemes": is_phonemes,
                }
            )
            return [0.0, 0.25, -0.25, 0.0], 24000

    class FakeZHG2P:
        def __init__(self, version: str | None = None) -> None:
            self.version = version

        def __call__(self, text: str) -> tuple[str, list[Any]]:
            g2p_calls.append((text, self.version))
            return "ni3 xau3", []

    fake_kokoro_mod = types.ModuleType("kokoro_onnx")
    fake_kokoro_mod.Kokoro = FakeKokoroWithVocab  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", fake_kokoro_mod)

    fake_misaki = types.ModuleType("misaki")
    fake_misaki_zh = types.ModuleType("misaki.zh")
    fake_misaki_zh.ZHG2P = FakeZHG2P  # type: ignore[attr-defined]
    fake_misaki.zh = fake_misaki_zh  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "misaki", fake_misaki)
    monkeypatch.setitem(sys.modules, "misaki.zh", fake_misaki_zh)

    prov_v10 = LocalKokoroTTSProvider(
        LocalKokoroTTSConfig(
            enabled=True,
            model_path=str(v10_model),
            voices_path=str(v10_voices),
            default_voice="zf_xiaobei",
            lang="cmn",
        )
    )
    res_v10 = asyncio.run(prov_v10.synthesize("你好", voice="zf_xiaobei", response_format="wav"))
    assert res_v10.voice == "zf_xiaobei"
    assert init_calls[-1]["vocab_config"] is None
    assert g2p_calls == []
    assert create_calls[-1]["text"] == "你好"
    assert create_calls[-1]["lang"] == "cmn"
    assert create_calls[-1]["is_phonemes"] is False

    # 2. English voice (af_heart / bf_emma) with config.lang="cmn" resolves en-us/en-gb
    #    and does NOT invoke Chinese G2P or fail when misaki is missing.
    monkeypatch.setitem(sys.modules, "misaki", None)  # type: ignore[arg-type]
    monkeypatch.setitem(sys.modules, "misaki.zh", None)  # type: ignore[arg-type]
    res_en_us = asyncio.run(prov_v10.synthesize("Hello there", voice="af_heart", response_format="wav"))
    assert res_en_us.voice == "af_heart"
    assert create_calls[-1]["text"] == "Hello there"
    assert create_calls[-1]["lang"] == "en-us"
    assert create_calls[-1]["is_phonemes"] is False

    res_en_gb = asyncio.run(prov_v10.synthesize("Cheerio", voice="bf_emma", response_format="wav"))
    assert res_en_gb.voice == "bf_emma"
    assert create_calls[-1]["lang"] == "en-gb"
    assert create_calls[-1]["is_phonemes"] is False

    # 3. Kokoro v1.1-zh with sibling config.json passes vocab_config, uses ZHG2P(version="1.1") + is_phonemes=True,
    #    and still handles English af_heart without misaki.
    v11_dir = tmp_path / "v11"
    v11_dir.mkdir()
    v11_model = v11_dir / "kokoro-v1.1-zh.onnx"
    v11_voices = v11_dir / "voices-v1.1-zh.bin"
    v11_vocab = v11_dir / "config.json"
    v11_model.write_bytes(b"fake-v11-onnx")
    v11_voices.write_bytes(b"fake-v11-voices")
    v11_vocab.write_text('{"vocab": {}}', encoding="utf-8")

    prov_v11 = LocalKokoroTTSProvider(
        LocalKokoroTTSConfig(
            enabled=True,
            model_path=str(v11_model),
            voices_path=str(v11_voices),
            default_voice="zf_001",
            lang="cmn",
        )
    )
    # English voice on v1.1-zh without misaki still succeeds with lang="en-us"
    res_v11_en = asyncio.run(prov_v11.synthesize("Hello", voice="af_heart", response_format="wav"))
    assert res_v11_en.voice == "af_heart"
    assert init_calls[-1]["vocab_config"] == str(v11_vocab)
    assert prov_v11._model_key == (str(v11_model), str(v11_voices), str(v11_vocab))
    assert create_calls[-1]["lang"] == "en-us"
    assert create_calls[-1]["is_phonemes"] is False

    # Chinese voice on v1.1-zh with misaki uses ZHG2P(version="1.1") + is_phonemes=True
    monkeypatch.setitem(sys.modules, "misaki", fake_misaki)
    monkeypatch.setitem(sys.modules, "misaki.zh", fake_misaki_zh)
    res_v11_zh = asyncio.run(prov_v11.synthesize("你好", voice="zf_001", response_format="wav"))
    assert res_v11_zh.voice == "zf_001"
    assert g2p_calls == [("你好", "1.1")]
    assert create_calls[-1]["text"] == "ni3 xau3"
    assert create_calls[-1]["is_phonemes"] is True


# ---------------------------------------------------------------------------
# MiniMaxTTSProvider tests
# ---------------------------------------------------------------------------


def test_minimax_tts_availability_and_synthesize(monkeypatch: pytest.MonkeyPatch) -> None:
    prov_disabled = MiniMaxTTSProvider(MiniMaxTTSConfig(enabled=False))
    assert prov_disabled.is_available()[0] is False

    prov_no_key = MiniMaxTTSProvider(MiniMaxTTSConfig(enabled=True, api_key=""))
    assert prov_no_key.is_available()[0] is False

    captured: list[dict[str, Any]] = []
    expected_audio = b"ID3fake-minimax-mp3-bytes"
    next_response: dict[str, Any] = {
        "status_code": 200,
        "json": {
            "base_resp": {"status_code": 0, "status_msg": "success"},
            "data": {"audio": expected_audio.hex(), "status": 2},
        },
    }

    class FakeAsyncResponse:
        def __init__(self, spec: dict[str, Any]) -> None:
            self.status_code = spec["status_code"]
            self._json = spec["json"]
            self.text = str(spec.get("text", ""))
            self.reason_phrase = "ERR"

        def json(self) -> dict[str, Any]:
            return self._json

    class FakeAsyncClient:
        def __init__(self, timeout: float = 60.0) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(
            self, url: str, *, headers: dict[str, str], json: dict[str, Any]
        ) -> FakeAsyncResponse:
            captured.append({"url": url, "headers": dict(headers), "json": json})
            return FakeAsyncResponse(next_response)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    cfg = MiniMaxTTSConfig(
        enabled=True,
        base_url="https://api.minimax.chat",
        api_key="mm-test-key",
        group_id="1234567890",
        model="speech-02-hd",
        default_voice="female-tianmei",
        timeout_seconds=45.0,
    )
    prov = MiniMaxTTSProvider(cfg)
    assert prov.name == "minimax_tts"
    assert prov.kind == "remote"
    assert prov.is_available() == (True, None)

    voices = asyncio.run(prov.list_voices())
    assert len(voices) == len(MINIMAX_TTS_VOICES)
    assert any(v.id == "male-qn-qingse" for v in voices)

    res = asyncio.run(prov.synthesize("测试 MiniMax 语音合成", speed=1.25, response_format="mp3"))
    assert res.audio_bytes == expected_audio
    assert res.provider == "minimax_tts"
    assert res.voice == "female-tianmei"
    assert res.format == "mp3"
    assert res.media_type == "audio/mpeg"

    req = captured[-1]
    assert req["url"] == "https://api.minimax.chat/v1/t2a_v2?GroupId=1234567890"
    assert req["headers"]["Authorization"] == "Bearer mm-test-key"
    assert req["json"]["model"] == "speech-02-hd"
    assert req["json"]["stream"] is False
    assert req["json"]["voice_setting"]["voice_id"] == "female-tianmei"
    assert req["json"]["voice_setting"]["speed"] == 1.25
    assert req["json"]["audio_setting"]["format"] == "mp3"

    # Without group_id
    cfg_no_group = MiniMaxTTSConfig(
        enabled=True,
        base_url="https://api.minimax.chat/v1",
        api_key="mm-test-key",
        group_id="",
    )
    prov_no_group = MiniMaxTTSProvider(cfg_no_group)
    asyncio.run(prov_no_group.synthesize("hello", voice="English_Graceful_Lady", response_format="wav"))
    assert captured[-1]["url"] == "https://api.minimax.chat/v1/t2a_v2"
    assert captured[-1]["json"]["audio_setting"]["format"] == "wav"

    # API-level error handling
    next_response["json"] = {
        "base_resp": {"status_code": 1004, "status_msg": "invalid api key"},
        "data": {},
    }
    with pytest.raises(RuntimeError, match="MiniMax TTS error 1004"):
        asyncio.run(prov.synthesize("boom"))


# ---------------------------------------------------------------------------
# VolcengineTTSProvider tests
# ---------------------------------------------------------------------------


def test_volcengine_tts_availability_and_synthesize(monkeypatch: pytest.MonkeyPatch) -> None:
    assert VolcengineTTSProvider(VolcengineTTSConfig(enabled=False)).is_available()[0] is False
    assert (
        VolcengineTTSProvider(
            VolcengineTTSConfig(enabled=True, app_id="", access_token="tok")
        ).is_available()[0]
        is False
    )
    assert (
        VolcengineTTSProvider(
            VolcengineTTSConfig(enabled=True, app_id="app1", access_token="")
        ).is_available()[0]
        is False
    )

    captured: list[dict[str, Any]] = []
    expected_audio = b"ID3fake-volcengine-mp3-bytes"
    next_response: dict[str, Any] = {
        "status_code": 200,
        "json": {
            "reqid": "test-req-id",
            "code": 3000,
            "message": "Success",
            "data": base64.b64encode(expected_audio).decode("ascii"),
        },
    }

    class FakeAsyncResponse:
        def __init__(self, spec: dict[str, Any]) -> None:
            self.status_code = spec["status_code"]
            self._json = spec["json"]
            self.text = str(spec.get("text", ""))
            self.reason_phrase = "ERR"

        def json(self) -> dict[str, Any]:
            return self._json

    class FakeAsyncClient:
        def __init__(self, timeout: float = 60.0) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(
            self, url: str, *, headers: dict[str, str], json: dict[str, Any]
        ) -> FakeAsyncResponse:
            captured.append({"url": url, "headers": dict(headers), "json": json})
            return FakeAsyncResponse(next_response)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    cfg = VolcengineTTSConfig(
        enabled=True,
        base_url="https://openspeech.bytedance.com/api/v1/tts",
        app_id="123456789",
        access_token="volc-test-token",
        cluster="volcano_tts",
        default_voice="BV001_streaming",
        timeout_seconds=30.0,
    )
    prov = VolcengineTTSProvider(cfg)
    assert prov.name == "volcengine_tts"
    assert prov.kind == "remote"
    assert prov.is_available() == (True, None)

    voices = asyncio.run(prov.list_voices())
    assert len(voices) == len(VOLCENGINE_TTS_VOICES)
    assert any(v.id == "BV001_streaming" for v in voices)

    res = asyncio.run(
        prov.synthesize("你好，火山引擎豆包", voice="BV700_V2_streaming", speed=1.2, response_format="mp3")
    )
    assert res.audio_bytes == expected_audio
    assert res.provider == "volcengine_tts"
    assert res.voice == "BV700_V2_streaming"
    assert res.format == "mp3"
    assert res.media_type == "audio/mpeg"

    req = captured[-1]
    assert req["url"] == "https://openspeech.bytedance.com/api/v1/tts"
    assert req["headers"]["Authorization"] == "Bearer;volc-test-token"
    assert req["json"]["app"] == {
        "appid": "123456789",
        "token": "volc-test-token",
        "cluster": "volcano_tts",
    }
    assert req["json"]["audio"]["voice_type"] == "BV700_V2_streaming"
    assert req["json"]["audio"]["encoding"] == "mp3"
    assert req["json"]["audio"]["speed_ratio"] == 1.2
    assert req["json"]["request"]["operation"] == "query"
    assert req["json"]["request"]["text"] == "你好，火山引擎豆包"
    assert len(req["json"]["request"]["reqid"]) >= 32

    # Error code != 3000
    next_response["json"] = {"code": 3011, "message": "invalid cluster", "data": ""}
    with pytest.raises(RuntimeError, match="Volcengine TTS error 3011"):
        asyncio.run(prov.synthesize("fail"))
