"""Unit tests for FastAPI endpoints, fallback, compare, LLM refiner, and optional local providers."""

from __future__ import annotations

import importlib.util
import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_hub.config import (
    AppConfig,
    ConfigManager,
    DashScopeASRConfig,
    DeepgramASRConfig,
    LLMConfig,
    LocalMLXConfig,
    OpenAIASRConfig,
    OpenAIASREndpointConfig,
    VolcengineASRConfig,
)
from asr_hub.llm.refiner import LLMRefiner, RefineResult
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.local_funasr import LocalFunASRProvider
from asr_hub.providers.local_sensevoice import LocalSenseVoiceProvider
from asr_hub.providers.local_whisper import LocalWhisperProvider
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.server import create_app


def _make_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x01\x00" * 3200)  # 0.2s
    return buf.getvalue()


class _FakeProvider(BaseASRProvider):
    def __init__(self, name: str, text: str = "", fail: bool = False) -> None:
        self.name = name
        self.label = f"Fake {name}"
        self.description = "Fake test provider"
        self._text = text
        self._fail = fail

    def transcribe(self, pcm_bytes: bytes, sample_rate: int = 16000, timeout: float = 45.0) -> ASRResult:
        if self._fail:
            raise RuntimeError(f"{self.name} boom")
        return ASRResult(text=self._text, provider=self.name, latency_ms=12)


class _FakeRefiner(LLMRefiner):
    def is_configured(self) -> bool:
        return True

    async def refine(self, text: str, mode: str = "polish", custom_prompt: str | None = None) -> RefineResult:
        if mode == "none":
            return RefineResult(text=text, mode="none", model="fake-llm", latency_ms=0)
        return RefineResult(text=f"[{mode}] {text}", mode=mode, model="fake-llm", latency_ms=25)


def _build_test_client(tmp_path: Path, enable_ui: bool = True) -> TestClient:
    cfg = AppConfig(
        enable_ui=enable_ui,
        enabled_providers=["fail_p", "ok_p", "second_p"],
        state_dir=str(tmp_path / "state"),
        llm=LLMConfig(enabled=True, api_key="sk-testsecret1234", model="fake-llm"),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    reg = ProviderRegistry(cfg)
    reg.register(_FakeProvider("fail_p", fail=True))
    reg.register(_FakeProvider("ok_p", text="你好世界"))
    reg.register(_FakeProvider("second_p", text="你好，世界！"))
    app = create_app(config_manager=mgr, registry=reg, refiner=_FakeRefiner(cfg.llm))
    return TestClient(app)


def test_health_and_ui_toggle(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path, enable_ui=True)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["ui_enabled"] is True

    ui = client.get("/")
    assert ui.status_code == 200
    assert "ASR Hub" in ui.text

    api_only = _build_test_client(tmp_path, enable_ui=False)
    assert api_only.get("/").status_code == 404


def test_providers_endpoint_and_local_unavailable_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate optional local packages not installed
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
        if name in ("faster_whisper", "sherpa_onnx", "funasr"):
            return None
        return real_find_spec(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    client = _build_test_client(tmp_path)
    r = client.get("/api/providers")
    assert r.status_code == 200
    by_name = {p["name"]: p for p in r.json()["providers"]}

    for name, extra in (
        ("local_whisper", "local-whisper"),
        ("local_sensevoice", "local-sensevoice"),
        ("local_funasr", "local-funasr"),
    ):
        assert by_name[name]["available"] is False
        assert extra in (by_name[name]["install_hint"] or "")
        assert extra in (by_name[name]["unavailable_reason"] or "")

    # Calling unavailable local provider directly raises clear error
    cfg = AppConfig()
    for prov in (
        LocalWhisperProvider(cfg.local_whisper),
        LocalSenseVoiceProvider(cfg.local_sensevoice),
        LocalFunASRProvider(cfg.local_funasr),
    ):
        with pytest.raises(RuntimeError, match="not installed"):
            prov.transcribe(b"\x00\x00" * 1600)


def test_auto_fallback_and_llm_refine(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    wav = _make_wav_bytes()

    r = client.post(
        "/api/transcribe",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={"provider": "auto", "llm_mode": "polish"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "ok_p"
    assert body["raw_text"] == "你好世界"
    assert body["refined_text"] == "[polish] 你好世界"
    assert body["text"] == "[polish] 你好世界"
    assert len(body["fallback_attempts"]) == 1
    assert body["fallback_attempts"][0]["provider"] == "fail_p"


def test_multi_provider_compare(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    wav = _make_wav_bytes()

    r = client.post(
        "/api/transcribe",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={"providers": "ok_p,second_p,fail_p"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "compare"
    by_p = {item["provider"]: item for item in body["results"]}
    assert by_p["ok_p"]["ok"] is True and by_p["ok_p"]["text"] == "你好世界"
    assert by_p["second_p"]["ok"] is True and by_p["second_p"]["text"] == "你好，世界！"
    assert by_p["fail_p"]["ok"] is False


def test_openai_compatible_transcriptions(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    wav = _make_wav_bytes()

    # Default JSON format with whisper-1 mapped to auto
    r_json = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={"model": "whisper-1", "response_format": "json"},
    )
    assert r_json.status_code == 200
    assert r_json.json() == {"text": "你好世界"}

    # Plain text format
    r_text = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={"model": "second_p", "response_format": "text"},
    )
    assert r_text.status_code == 200
    assert r_text.text == "你好，世界！"

    # Verbose JSON with LLM mode
    r_verbose = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav, "audio/wav")},
        data={"model": "ok_p", "response_format": "verbose_json", "llm_mode": "summary"},
    )
    assert r_verbose.status_code == 200
    vb = r_verbose.json()
    assert vb["text"] == "[summary] 你好世界"
    assert vb["raw_text"] == "你好世界"
    assert vb["provider"] == "ok_p"


def test_config_api_masks_secrets(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)
    r = client.get("/api/config")
    assert r.status_code == 200
    assert r.json()["llm"]["api_key"] == "sk-***1234"
    assert "testsecret" not in r.text

    r2 = client.put(
        "/api/config",
        json={"llm": {"api_key": "sk-***1234", "model": "gpt-4o"}},
    )
    assert r2.status_code == 200
    assert r2.json()["llm"]["model"] == "gpt-4o"
    assert r2.json()["llm"]["api_key"] == "sk-***1234"


def test_new_asr_providers_listed_and_dynamic_extra_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, *args: object, **kwargs: object) -> object:
        if name in ("sherpa_onnx", "mlx_whisper", "mlx_audio"):
            return None
        return real_find_spec(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    client = _build_test_client(tmp_path)

    r = client.get("/api/providers")
    assert r.status_code == 200
    by_name = {p["name"]: p for p in r.json()["providers"]}
    for expected in (
        "dashscope",
        "deepgram",
        "volcengine_asr",
        "local_sherpa_streaming",
        "local_mlx",
    ):
        assert expected in by_name
        assert by_name[expected]["available"] is False

    assert by_name["dashscope"]["supports_streaming"] is True
    assert by_name["deepgram"]["supports_streaming"] is True
    assert by_name["volcengine_asr"]["supports_streaming"] is True
    assert by_name["local_sherpa_streaming"]["supports_streaming"] is True
    assert by_name["local_mlx"]["supports_streaming"] is False
    assert "local-sensevoice" in (by_name["local_sherpa_streaming"]["install_hint"] or "")
    assert "local-mlx" in (by_name["local_mlx"]["install_hint"] or "")

    # Add dynamic OpenAI-compat extra endpoints and enable cloud streaming providers via PUT /api/config
    r_put = client.put(
        "/api/config",
        json={
            "glossary": ["Kubernetes", "错词=>正词"],
            "dashscope_asr": {"enabled": True, "api_key": "sk-dash12345678"},
            "deepgram_asr": {"enabled": True, "api_key": "dg-deep12345678"},
            "volcengine_asr": {
                "enabled": True,
                "app_id": "app-1",
                "access_token": "vt-volc12345678",
            },
            "openai_asr": {
                "enabled": True,
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-oai12345678",
                "extra_endpoints": [
                    {
                        "name": "groq",
                        "label": "Groq Whisper",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_groq12345678",
                        "model": "whisper-large-v3-turbo",
                    },
                    {
                        "name": "siliconflow",
                        "label": "SiliconFlow",
                        "base_url": "https://api.siliconflow.cn/v1",
                        "api_key": "sk-sf12345678",
                        "model": "FunAudioLLM/SenseVoiceSmall",
                    },
                ],
            },
        },
    )
    assert r_put.status_code == 200
    assert "dash12345678" not in r_put.text
    assert "groq12345678" not in r_put.text

    r_after = client.get("/api/providers")
    after_by_name = {p["name"]: p for p in r_after.json()["providers"]}
    assert after_by_name["dashscope"]["available"] is True
    assert after_by_name["deepgram"]["available"] is True
    assert after_by_name["volcengine_asr"]["available"] is True
    assert after_by_name["openai_compat"]["available"] is True
    assert after_by_name["openai_compat:groq"]["available"] is True
    assert after_by_name["openai_compat:groq"]["label"] == "Groq Whisper"
    assert after_by_name["openai_compat:siliconflow"]["available"] is True

    # Removing an extra endpoint cleanly unregisters it
    r_remove = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "name": "groq",
                        "label": "Groq Updated",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": r_put.json()["openai_asr"]["extra_endpoints"][0]["api_key"],
                        "model": "whisper-large-v3-turbo",
                    }
                ]
            }
        },
    )
    assert r_remove.status_code == 200
    r_final = client.get("/api/providers")
    final_by_name = {p["name"]: p for p in r_final.json()["providers"]}
    assert "openai_compat:groq" in final_by_name
    assert final_by_name["openai_compat:groq"]["label"] == "Groq Updated"
    assert "openai_compat:siliconflow" not in final_by_name


def test_registry_glossary_propagation_and_streaming_resolution(tmp_path: Path) -> None:
    cfg = AppConfig(
        state_dir=str(tmp_path / "state"),
        enabled_providers=["dashscope", "deepgram", "volcengine_asr", "openai_compat:groq"],
        glossary=["QuickLab", "错词=>正词"],
        dashscope_asr=DashScopeASRConfig(enabled=True, api_key="sk-dash-test"),
        deepgram_asr=DeepgramASRConfig(enabled=True, api_key="dg-deep-test"),
        volcengine_asr=VolcengineASRConfig(
            enabled=True, app_id="app-1", access_token="vt-token-test"
        ),
        local_mlx=LocalMLXConfig(enabled=False),
        openai_asr=OpenAIASRConfig(
            enabled=True,
            base_url="https://api.openai.com/v1",
            api_key="sk-oai-test",
            extra_endpoints=[
                OpenAIASREndpointConfig(
                    name="groq",
                    label="Groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key="gsk-test",
                    model="whisper-large-v3-turbo",
                )
            ],
        ),
    )
    reg = ProviderRegistry(cfg)

    # Glossary propagated to openai_compat, extra endpoint, local_mlx, local_whisper, and deepgram
    assert reg.get("openai_compat").glossary_prompt == "QuickLab, 正词"  # type: ignore[attr-defined]
    assert reg.get("openai_compat:groq").glossary_prompt == "QuickLab, 正词"  # type: ignore[attr-defined]
    assert reg.get("local_mlx").glossary_prompt == "QuickLab, 正词"  # type: ignore[attr-defined]
    assert reg.get("deepgram").glossary_terms == ["QuickLab", "正词"]  # type: ignore[attr-defined]

    # Streaming resolution includes all 3 enabled cloud streaming providers and excludes non-streaming groq
    candidates = reg.resolve_streaming_candidates("auto")
    assert [p.name for p in candidates] == ["dashscope", "deepgram", "volcengine_asr"]
    assert [p.name for p in reg.resolve_streaming_candidates("deepgram")] == ["deepgram"]
    with pytest.raises(ValueError, match="does not support streaming"):
        reg.resolve_streaming_candidates("openai_compat:groq")

    # sync_config updates glossary across all providers
    updated_cfg = cfg.model_copy(update={"glossary": ["Kubernetes", "Docker"]})
    reg.sync_config(updated_cfg)
    assert reg.get("openai_compat").glossary_prompt == "Kubernetes, Docker"  # type: ignore[attr-defined]
    assert reg.get("openai_compat:groq").glossary_prompt == "Kubernetes, Docker"  # type: ignore[attr-defined]
    assert reg.get("local_mlx").glossary_prompt == "Kubernetes, Docker"  # type: ignore[attr-defined]
    assert reg.get("deepgram").glossary_terms == ["Kubernetes", "Docker"]  # type: ignore[attr-defined]


def test_config_api_extra_endpoint_security_and_validation(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # Seed primary openai_asr and one extra endpoint
    r_seed = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "enabled": True,
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-oaisecret1111",
                "extra_endpoints": [
                    {
                        "name": "groq",
                        "label": "Groq",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_groqsecret2222",
                        "model": "whisper-large-v3-turbo",
                    }
                ],
            }
        },
    )
    assert r_seed.status_code == 200
    seed_oai = r_seed.json()["openai_asr"]
    ep = seed_oai["extra_endpoints"][0]
    assert ep["id"]

    # F1: Cross-origin base_url change with masked api_key returns HTTP 400
    r_cross = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "base_url": "https://api.groq.com/openai/v1",
                "api_key": seed_oai["api_key"],
            }
        },
    )
    assert r_cross.status_code == 400
    assert "base_url origin" in r_cross.json()["detail"]

    # F3: Duplicate normalized slugs return HTTP 400
    r_dup = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "id": ep["id"],
                        "name": "groq",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": ep["api_key"],
                    },
                    {
                        "name": "openai_compat:groq",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_otherkey3333",
                    },
                ]
            }
        },
    )
    assert r_dup.status_code == 400
    assert "Duplicate" in r_dup.json()["detail"]

    # F2: Renaming slug while round-tripping id + masked api_key succeeds and re-registers provider cleanly
    r_rename = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "id": ep["id"],
                        "name": "groq_fast",
                        "label": "Groq Fast",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": ep["api_key"],
                        "model": "whisper-large-v3-turbo",
                    }
                ]
            }
        },
    )
    assert r_rename.status_code == 200
    renamed_ep = r_rename.json()["openai_asr"]["extra_endpoints"][0]
    assert renamed_ep["id"] == ep["id"]
    assert renamed_ep["api_key"] == ep["api_key"]

    by_name = {p["name"]: p for p in client.get("/api/providers").json()["providers"]}
    assert "openai_compat:groq_fast" in by_name
    assert by_name["openai_compat:groq_fast"]["available"] is True
    assert "openai_compat:groq" not in by_name

    # Unsafe XSS slug returns HTTP 400
    r_xss = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "name": 'groq"><img src=x onerror=alert(1)>',
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_badslug1234",
                    }
                ]
            }
        },
    )
    assert r_xss.status_code == 400
    assert "Invalid OpenAI-compat extra endpoint slug" in r_xss.json()["detail"]

    # Duplicate extra-endpoint IDs return HTTP 400
    r_dup_id = client.put(
        "/api/config",
        json={
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "id": "same-id-42",
                        "name": "groq_one",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_one1234",
                    },
                    {
                        "id": "same-id-42",
                        "name": "groq_two",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_two5678",
                    },
                ]
            }
        },
    )
    assert r_dup_id.status_code == 400
    assert "Duplicate OpenAI-compat extra endpoint id" in r_dup_id.json()["detail"]

    # F5Relay compatibility: PUT /api/config omitting blank llm.api_key preserves existing key
    r_llm_omit = client.put(
        "/api/config",
        json={"llm": {"enabled": True, "model": "gpt-4.1-mini"}},
    )
    assert r_llm_omit.status_code == 200
    assert r_llm_omit.json()["llm"]["model"] == "gpt-4.1-mini"
    assert r_llm_omit.json()["llm"]["api_key"] == "sk-***1234"
