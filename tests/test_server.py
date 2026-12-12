"""Unit tests for FastAPI endpoints, fallback, compare, LLM refiner, and optional local providers."""

from __future__ import annotations

import importlib.util
import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_hub.config import AppConfig, ConfigManager, LLMConfig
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
