"""Unit tests for LocalSherpaStreamingProvider and LocalMLXProvider (all heavy deps mocked)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import queue
import struct
import sys
import threading
import time
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from asr_hub.config import LocalMLXConfig, LocalSherpaStreamingConfig
from asr_hub.providers.local_mlx import LocalMLXProvider
from asr_hub.providers.local_sherpa_streaming import LocalSherpaStreamingProvider


def _make_pcm(num_samples: int = 320, value: int = 16384) -> bytes:
    return struct.pack(f"<{num_samples}h", *([value] * num_samples))


def _fake_spec(name: str) -> importlib.machinery.ModuleSpec:
    return importlib.machinery.ModuleSpec(name=name, loader=None)


# ---------------------------------------------------------------------------
# LocalSherpaStreamingProvider tests
# ---------------------------------------------------------------------------


class _FakeOnlineStream:
    def __init__(self) -> None:
        self.waveforms: list[tuple[int, list[float]]] = []
        self.finished = False
        self.decoded_chunks = 0
        self.pending_decodes = 0

    def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
        self.waveforms.append((sample_rate, list(samples)))
        if samples:
            self.pending_decodes += 1

    def input_finished(self) -> None:
        self.finished = True


class _FakeOnlineRecognizer:
    def __init__(self, partials: list[str], final_text: str) -> None:
        self._partials = list(partials)
        self._final_text = final_text
        self.streams: list[_FakeOnlineStream] = []

    def create_stream(self) -> _FakeOnlineStream:
        stream = _FakeOnlineStream()
        self.streams.append(stream)
        return stream

    def is_ready(self, stream: _FakeOnlineStream) -> bool:
        return stream.pending_decodes > 0

    def decode_stream(self, stream: _FakeOnlineStream) -> None:
        stream.pending_decodes -= 1
        stream.decoded_chunks += 1

    def get_result(self, stream: _FakeOnlineStream) -> str:
        if stream.finished:
            return self._final_text
        if stream.decoded_chunks <= 0:
            return ""
        idx = min(stream.decoded_chunks - 1, len(self._partials) - 1)
        return self._partials[idx]


def _install_fake_sherpa(
    monkeypatch: pytest.MonkeyPatch,
    partials: list[str] | None = None,
    final_text: str = "你好世界",
) -> tuple[dict[str, Any], _FakeOnlineRecognizer]:
    captured: dict[str, Any] = {}
    recognizer = _FakeOnlineRecognizer(
        partials=partials if partials is not None else ["你", "你好", "你好"],
        final_text=final_text,
    )

    class _OnlineRecognizerAPI:
        @staticmethod
        def from_transducer(**kwargs: Any) -> _FakeOnlineRecognizer:
            captured["factory"] = "transducer"
            captured["kwargs"] = kwargs
            return recognizer

        @staticmethod
        def from_paraformer(**kwargs: Any) -> _FakeOnlineRecognizer:
            captured["factory"] = "paraformer"
            captured["kwargs"] = kwargs
            return recognizer

        @staticmethod
        def from_zipformer2_ctc(**kwargs: Any) -> _FakeOnlineRecognizer:
            captured["factory"] = "zipformer2_ctc"
            captured["kwargs"] = kwargs
            return recognizer

    fake_mod = types.ModuleType("sherpa_onnx")
    fake_mod.OnlineRecognizer = _OnlineRecognizerAPI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_mod)

    real_find_spec = importlib.util.find_spec

    def _patched_find_spec(name: str, package: str | None = None) -> Any:
        if name == "sherpa_onnx":
            return _fake_spec("sherpa_onnx")
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _patched_find_spec)
    return captured, recognizer


def _create_model_dir(tmp_path: Path, files: list[str]) -> Path:
    d = tmp_path / "sherpa_model"
    d.mkdir(parents=True, exist_ok=True)
    for fname in files:
        (d / fname).write_bytes(b"stub")
    return d


def test_sherpa_streaming_lazy_import() -> None:
    # Importing the provider module must NOT eagerly import sherpa_onnx
    assert "sherpa_onnx" not in sys.modules or isinstance(sys.modules["sherpa_onnx"], types.ModuleType)
    provider = LocalSherpaStreamingProvider(LocalSherpaStreamingConfig())
    assert provider.name == "local_sherpa_streaming"
    assert provider.kind == "local"
    assert provider.supports_streaming is True
    assert provider.install_hint == "uv sync --extra local-sensevoice"


def test_sherpa_streaming_availability_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Disabled in config
    p_disabled = LocalSherpaStreamingProvider(LocalSherpaStreamingConfig(enabled=False))
    ok, reason = p_disabled.is_available()
    assert not ok
    assert reason and "disabled" in reason.lower()

    # Enabled, sherpa_onnx missing
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, pkg=None: None if name == "sherpa_onnx" else real_find_spec(name, pkg),
    )
    p_no_pkg = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(tmp_path))
    )
    ok, reason = p_no_pkg.is_available()
    assert not ok
    assert reason and "local-sensevoice" in reason

    # sherpa_onnx present, but missing model_dir / tokens.txt
    _install_fake_sherpa(monkeypatch)
    p_empty = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir="")
    )
    ok, reason = p_empty.is_available()
    assert not ok
    assert reason and "model_dir" in reason

    p_missing_dir = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(tmp_path / "nonexistent"))
    )
    ok, reason = p_missing_dir.is_available()
    assert not ok
    assert reason and "does not exist" in reason

    empty_dir = _create_model_dir(tmp_path / "empty", ["tokens.txt"])
    p_no_onnx = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(empty_dir))
    )
    ok, reason = p_no_onnx.is_available()
    assert not ok
    assert reason and "Could not detect" in reason


@pytest.mark.parametrize(
    ("files", "configured_type", "expected_factory"),
    [
        (
            ["tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx"],
            "auto",
            "transducer",
        ),
        (
            ["tokens.txt", "encoder-epoch-99.int8.onnx", "decoder-epoch-99.onnx"],
            "auto",
            "paraformer",
        ),
        (
            ["tokens.txt", "model.int8.onnx"],
            "auto",
            "zipformer2_ctc",
        ),
        (
            ["tokens.txt", "encoder.onnx", "decoder.onnx", "joiner.onnx"],
            "paraformer",
            "paraformer",
        ),
    ],
)
def test_sherpa_streaming_model_autodetect_and_batch_transcribe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    files: list[str],
    configured_type: str,
    expected_factory: str,
) -> None:
    model_dir = _create_model_dir(tmp_path, files)
    captured, recognizer = _install_fake_sherpa(monkeypatch, final_text="流式识别结果")

    cfg = LocalSherpaStreamingConfig(
        enabled=True,
        model_dir=str(model_dir),
        model_type=configured_type,
        num_threads=2,
        decoding_method="greedy_search",
    )
    provider = LocalSherpaStreamingProvider(cfg)
    ok, reason = provider.is_available()
    assert ok and reason is None

    res = provider.transcribe(_make_pcm(400), sample_rate=16000)
    assert res.text == "流式识别结果"
    assert res.provider == "local_sherpa_streaming"
    assert res.extra["model_type"] == expected_factory
    assert captured["factory"] == expected_factory
    assert captured["kwargs"]["num_threads"] == 2
    assert len(recognizer.streams) == 1
    stream = recognizer.streams[0]
    assert stream.finished is True
    # Waveform fed + tail padding fed
    assert len(stream.waveforms) == 2
    assert len(stream.waveforms[0][1]) == 400
    assert len(stream.waveforms[1][1]) > 0


def test_sherpa_streaming_stream_transcribe_partials_dedup_and_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_model_dir(
        tmp_path, ["tokens.txt", "encoder.onnx", "decoder.onnx"]
    )
    _, recognizer = _install_fake_sherpa(
        monkeypatch,
        partials=["你", "你好", "你好"],  # duplicate should be deduplicated
        final_text="你好世界",
    )
    provider = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(model_dir))
    )

    q: queue.Queue[bytes | None] = queue.Queue()
    # Include unaligned byte boundary split across two chunks to verify leftover carry
    raw = _make_pcm(160)
    q.put(raw[:101])
    q.put(raw[101:])
    q.put(_make_pcm(160))
    q.put(None)

    partials: list[str] = []
    res = provider.stream_transcribe(q, on_partial=partials.append, sample_rate=16000, timeout=5.0)

    assert res.text == "你好世界"
    assert res.provider == "local_sherpa_streaming"
    assert res.latency_ms >= 0
    # Deduplicated: "你", "你好", then EOF flush "你好世界"
    assert partials == ["你", "你好", "你好世界"]
    assert recognizer.streams[0].finished is True


def test_sherpa_streaming_cancel_event_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_model_dir(tmp_path, ["tokens.txt", "model.onnx"])
    _install_fake_sherpa(monkeypatch, partials=["partial"], final_text="final")
    provider = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(model_dir))
    )

    # Cancel event stops cleanly
    q_cancel: queue.Queue[bytes | None] = queue.Queue()
    cancel = threading.Event()
    cancel.set()
    partials: list[str] = []
    res = provider.stream_transcribe(
        q_cancel, on_partial=partials.append, timeout=5.0, cancel_event=cancel
    )
    assert res.text == ""
    assert partials == []

    # Idle stall without audio raises TimeoutError
    q_timeout: queue.Queue[bytes | None] = queue.Queue()
    with pytest.raises(TimeoutError):
        provider.stream_transcribe(q_timeout, on_partial=lambda _: None, timeout=0.07)


def test_sherpa_streaming_continuous_audio_past_timeout_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_dir = _create_model_dir(tmp_path, ["tokens.txt", "model.onnx"])
    _install_fake_sherpa(
        monkeypatch,
        partials=["一", "一二", "一二三", "一二三四", "一二三四五"],
        final_text="长语音识别完成",
    )
    provider = LocalSherpaStreamingProvider(
        LocalSherpaStreamingConfig(enabled=True, model_dir=str(model_dir))
    )

    q: queue.Queue[bytes | None] = queue.Queue()

    def _feed_chunks() -> None:
        # 5 chunks spaced 0.03s apart (~0.15s total) > idle timeout of 0.07s
        for _ in range(5):
            time.sleep(0.03)
            q.put(_make_pcm(160))
        time.sleep(0.02)
        q.put(None)

    feeder = threading.Thread(target=_feed_chunks, daemon=True)
    feeder.start()
    partials: list[str] = []
    res = provider.stream_transcribe(q, on_partial=partials.append, timeout=0.07)
    feeder.join(timeout=2.0)

    assert res.text == "长语音识别完成"
    assert partials[-1] == "长语音识别完成"
    assert len(partials) >= 2


# ---------------------------------------------------------------------------
# LocalMLXProvider tests
# ---------------------------------------------------------------------------


def _patch_mlx_specs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    has_whisper: bool = False,
    has_audio: bool = False,
) -> None:
    real_find_spec = importlib.util.find_spec

    def _patched(name: str, package: str | None = None) -> Any:
        if name == "mlx_whisper":
            return _fake_spec("mlx_whisper") if has_whisper else None
        if name == "mlx_audio":
            return _fake_spec("mlx_audio") if has_audio else None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _patched)


def test_local_mlx_availability_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    # Disabled
    p = LocalMLXProvider(LocalMLXConfig(enabled=False))
    assert p.name == "local_mlx"
    assert p.kind == "local"
    assert p.supports_streaming is False
    assert p.install_hint == "uv sync --extra local-mlx"
    ok, reason = p.is_available()
    assert not ok and reason and "disabled" in reason.lower()

    # Non-Apple-Silicon platform
    p_linux = LocalMLXProvider(LocalMLXConfig(enabled=True))
    monkeypatch.setattr(p_linux, "_is_apple_silicon", lambda: False)
    _patch_mlx_specs(monkeypatch, has_whisper=True)
    ok, reason = p_linux.is_available()
    assert not ok and reason and "Apple Silicon" in reason

    # Apple Silicon, neither backend installed
    p_none = LocalMLXProvider(LocalMLXConfig(enabled=True, backend="auto"))
    monkeypatch.setattr(p_none, "_is_apple_silicon", lambda: True)
    _patch_mlx_specs(monkeypatch, has_whisper=False, has_audio=False)
    ok, reason = p_none.is_available()
    assert not ok and reason and "local-mlx" in reason

    # Explicit backend missing while other is installed
    p_audio_only = LocalMLXProvider(LocalMLXConfig(enabled=True, backend="mlx_audio"))
    monkeypatch.setattr(p_audio_only, "_is_apple_silicon", lambda: True)
    _patch_mlx_specs(monkeypatch, has_whisper=True, has_audio=False)
    ok, reason = p_audio_only.is_available()
    assert not ok and reason and "mlx-audio" in reason

    # Auto selects available backend
    p_auto = LocalMLXProvider(LocalMLXConfig(enabled=True, backend="auto"))
    monkeypatch.setattr(p_auto, "_is_apple_silicon", lambda: True)
    _patch_mlx_specs(monkeypatch, has_whisper=False, has_audio=True)
    ok, reason = p_auto.is_available()
    assert ok and reason is None


def test_local_mlx_whisper_transcribe_with_glossary_and_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    fake_whisper = types.ModuleType("mlx_whisper")

    def _fake_transcribe(audio: Any, **kwargs: Any) -> dict[str, Any]:
        captured["audio"] = audio
        captured["kwargs"] = kwargs
        if isinstance(audio, str):
            with wave.open(audio, "rb") as wf:
                captured["wav_rate"] = wf.getframerate()
                captured["wav_frames"] = wf.getnframes()
        return {"text": "  你好 MLX Whisper  ", "language": "zh"}

    fake_whisper.transcribe = _fake_transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_whisper)
    _patch_mlx_specs(monkeypatch, has_whisper=True, has_audio=False)

    cfg = LocalMLXConfig(
        enabled=True,
        backend="mlx_whisper",
        model="mlx-community/whisper-large-v3-turbo",
        language="zh",
        initial_prompt="",
    )
    provider = LocalMLXProvider(cfg, glossary_prompt="Antigravity, Sherpa")
    monkeypatch.setattr(provider, "_is_apple_silicon", lambda: True)

    res = provider.transcribe(_make_pcm(320), sample_rate=16000)
    assert res.text == "你好 MLX Whisper"
    assert res.provider == "local_mlx"
    assert res.extra["backend"] == "mlx_whisper"
    assert res.extra["model"] == "mlx-community/whisper-large-v3-turbo"
    assert res.extra["language"] == "zh"
    assert captured["kwargs"]["path_or_hf_repo"] == "mlx-community/whisper-large-v3-turbo"
    assert captured["kwargs"]["language"] == "zh"
    assert captured["kwargs"]["initial_prompt"] == "Antigravity, Sherpa"

    # Config initial_prompt takes precedence over glossary_prompt
    cfg.initial_prompt = "Custom Prompt"
    provider.transcribe(_make_pcm(160), sample_rate=8000)
    assert captured["kwargs"]["initial_prompt"] == "Custom Prompt"
    # Non-16kHz audio should have been written to a temp WAV and cleaned up after transcribe
    assert isinstance(captured["audio"], str)
    assert captured["wav_rate"] == 8000
    assert captured["wav_frames"] == 160
    assert not Path(captured["audio"]).exists()


def test_local_mlx_audio_prefers_load_model_and_avoids_cwd_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    captured: dict[str, Any] = {"load_calls": [], "generate_calls": []}

    fake_mlx_audio = types.ModuleType("mlx_audio")
    fake_stt = types.ModuleType("mlx_audio.stt")
    fake_generate = types.ModuleType("mlx_audio.stt.generate")

    class _FakeSTTModel:
        def generate(
            self,
            audio: str,
            language: str | None = None,
            initial_prompt: str | None = None,
        ) -> Any:
            with wave.open(audio, "rb") as wf:
                frames = wf.getnframes()
            captured["generate_calls"].append(
                {
                    "audio": audio,
                    "exists_during_call": Path(audio).is_file(),
                    "wav_frames": frames,
                    "language": language,
                    "initial_prompt": initial_prompt,
                }
            )
            return types.SimpleNamespace(text="  MLX Audio 内存推理  ", language="zh")

    def _fake_load_model(model_id: str) -> _FakeSTTModel:
        captured["load_calls"].append(model_id)
        return _FakeSTTModel()

    def _forbidden_generate_transcription(**kwargs: Any) -> Any:
        raise AssertionError("generate_transcription should not be called when load_model exists")

    fake_stt.load_model = _fake_load_model  # type: ignore[attr-defined]
    fake_generate.generate_transcription = _forbidden_generate_transcription  # type: ignore[attr-defined]
    fake_stt.generate = fake_generate  # type: ignore[attr-defined]
    fake_mlx_audio.stt = fake_stt  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_audio", fake_mlx_audio)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", fake_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.generate", fake_generate)
    _patch_mlx_specs(monkeypatch, has_whisper=False, has_audio=True)

    cfg = LocalMLXConfig(
        enabled=True,
        backend="auto",
        model="mlx-community/SenseVoiceSmall-mlx",
        language="zh",
    )
    provider = LocalMLXProvider(cfg, glossary_prompt="术语A, 术语B")
    monkeypatch.setattr(provider, "_is_apple_silicon", lambda: True)

    res1 = provider.transcribe(_make_pcm(480), sample_rate=16000)
    res2 = provider.transcribe(_make_pcm(320), sample_rate=16000)

    assert res1.text == "MLX Audio 内存推理"
    assert res2.text == "MLX Audio 内存推理"
    assert res1.provider == "local_mlx"
    assert res1.extra["backend"] == "mlx_audio"
    assert res1.extra["model"] == "mlx-community/SenseVoiceSmall-mlx"
    assert res1.extra["language"] == "zh"
    # Model loaded once and cached across calls
    assert captured["load_calls"] == ["mlx-community/SenseVoiceSmall-mlx"]
    assert len(captured["generate_calls"]) == 2
    first_call = captured["generate_calls"][0]
    assert first_call["exists_during_call"] is True
    assert first_call["wav_frames"] == 480
    assert first_call["language"] == "zh"
    assert first_call["initial_prompt"] == "术语A, 术语B"
    # Temp WAV deleted and CWD untouched
    assert not Path(first_call["audio"]).exists()
    assert list(tmp_path.iterdir()) == []


def test_local_mlx_audio_generate_transcription_fallback_isolates_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    captured: dict[str, Any] = {}

    fake_mlx_audio = types.ModuleType("mlx_audio")
    fake_stt = types.ModuleType("mlx_audio.stt")
    fake_generate = types.ModuleType("mlx_audio.stt.generate")

    def _fake_generate_transcription(
        model: str,
        audio: str,
        output_path: str = "transcript",
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> Any:
        captured["model"] = model
        captured["audio"] = audio
        captured["output_path"] = output_path
        captured["language"] = language
        captured["initial_prompt"] = initial_prompt
        # Simulate mlx-audio writing <output_path>.txt
        Path(f"{output_path}.txt").write_text("fallback transcript", encoding="utf-8")
        return types.SimpleNamespace(text="  MLX Audio Fallback  ", language="zh")

    fake_generate.generate_transcription = _fake_generate_transcription  # type: ignore[attr-defined]
    fake_stt.generate = fake_generate  # type: ignore[attr-defined]
    fake_mlx_audio.stt = fake_stt  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx_audio", fake_mlx_audio)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", fake_stt)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.generate", fake_generate)
    _patch_mlx_specs(monkeypatch, has_whisper=False, has_audio=True)

    cfg = LocalMLXConfig(
        enabled=True,
        backend="mlx_audio",
        model="mlx-community/SenseVoiceSmall-mlx",
        language="zh",
    )
    provider = LocalMLXProvider(cfg, glossary_prompt="术语A")
    monkeypatch.setattr(provider, "_is_apple_silicon", lambda: True)

    res = provider.transcribe(_make_pcm(320), sample_rate=16000)
    assert res.text == "MLX Audio Fallback"
    assert captured["output_path"] != "transcript"
    # Output file written into temp dir must be cleaned up, and CWD must remain untouched
    assert not Path(f"{captured['output_path']}.txt").exists()
    assert not Path(captured["audio"]).exists()
    assert list(tmp_path.iterdir()) == []


def test_local_mlx_empty_pcm_short_circuits_before_backend_or_temp_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_mlx_specs(monkeypatch, has_whisper=True, has_audio=False)
    provider = LocalMLXProvider(LocalMLXConfig(enabled=True, backend="mlx_whisper"))
    monkeypatch.setattr(provider, "_is_apple_silicon", lambda: True)

    def _forbidden_transcribe(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Backend should not be invoked for empty pcm_bytes")

    monkeypatch.setattr(provider, "_transcribe_mlx_whisper", _forbidden_transcribe)
    monkeypatch.setattr(provider, "_transcribe_mlx_audio", _forbidden_transcribe)

    res = provider.transcribe(b"", sample_rate=16000)
    assert res.text == ""
    assert res.provider == "local_mlx"
    assert res.latency_ms == 0
