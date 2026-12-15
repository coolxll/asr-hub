"""Unit tests for Agent-First (AX) CLI contracts: --json, stderr purity, exit codes, and --help."""

from __future__ import annotations

import io
import json
import socket
import ssl
import urllib.error
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from asr_hub.audio import AudioConversionError
from asr_hub.cli import (
    ExitCode,
    _classify_exception,
    _stderr_uvicorn_log_config,
    build_parser,
    main,
)
from asr_hub.diarization.models import DiarizationModelPaths
from asr_hub.providers.base import ASRResult
from asr_hub.providers.registry import LocalOnlyError, ProviderRegistry
from asr_hub.tts.base import TTSResult
from asr_hub.tts.registry import TTSRegistry


def _make_wav_file(path: Path, seconds: float = 0.5) -> Path:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * int(16000 * seconds))
    path.write_bytes(buf.getvalue())
    return path


def _run_main(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    with pytest.raises(SystemExit) as exc_info:
        main(argv)
    code = int(exc_info.value.code) if isinstance(exc_info.value.code, int) else 1
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_providers_json_asr_and_tts_stdout_purity(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in (["providers", "--json"], ["--json", "providers"]):
        code, out, err = _run_main(argv, capsys)
        assert code == ExitCode.OK
        assert err == ""
        data = json.loads(out)
        assert isinstance(data, list)
        assert any(item["name"] == "doubao" for item in data)

    code, out, err = _run_main(["providers", "--tts", "--json"], capsys)
    assert code == ExitCode.OK
    assert err == ""
    data = json.loads(out)
    assert isinstance(data, list)
    assert any(item["name"] == "edge" for item in data)


def test_transcribe_json_stdout_and_stderr_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    wav_path = _make_wav_file(tmp_path / "sample.wav")

    async def fake_transcribe_single(
        self: ProviderRegistry,
        pcm_bytes: bytes,
        provider_name: str = "auto",
        on_progress: Any = None,
        local_only: bool = False,
    ) -> tuple[ASRResult, list[dict[str, str]]]:
        if on_progress is not None:
            on_progress(1, 2, {"start_s": 0.0, "end_s": 10.0, "provider": "fake_asr"})
            on_progress(2, 2, {"start_s": 10.0, "end_s": 20.0, "provider": "fake_asr"})
        return (
            ASRResult(
                text="hello agent world",
                provider="fake_asr",
                latency_ms=42,
                extra={
                    "chunks": 2,
                    "segments": [
                        {"index": 0, "start_s": 0.0, "end_s": 10.0, "text": "hello agent"},
                        {"index": 1, "start_s": 10.0, "end_s": 20.0, "text": "world"},
                    ],
                },
            ),
            [],
        )

    monkeypatch.setattr(ProviderRegistry, "transcribe_single", fake_transcribe_single)

    code, out, err = _run_main(["transcribe", str(wav_path), "--json"], capsys)
    assert code == ExitCode.OK
    payload = json.loads(out)
    assert payload["provider"] == "fake_asr"
    assert payload["text"] == "hello agent world"
    assert payload["chunks"] == 2
    assert "[1/2] 00:00-00:10 (fake_asr)" in err
    assert "[2/2] 00:10-00:20 (fake_asr)" in err

    # With --format srt -o file --json: writes SRT file, logs to stderr, prints pure JSON to stdout
    srt_path = tmp_path / "out.srt"
    code, out, err = _run_main(
        ["transcribe", str(wav_path), "--format", "srt", "-o", str(srt_path), "--json"],
        capsys,
    )
    assert code == ExitCode.OK
    payload = json.loads(out)
    assert payload["output_path"] == str(srt_path)
    assert payload["format"] == "srt"
    assert "Saved transcript to" in err
    assert "-->" in srt_path.read_text(encoding="utf-8")


def test_speak_json_and_stdout_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    async def fake_synthesize(
        self: TTSRegistry,
        text: str,
        provider: str | None = None,
        voice: str | None = None,
        speed: float = 1.0,
        response_format: str = "mp3",
    ) -> tuple[TTSResult, list[dict[str, str]]]:
        return (
            TTSResult(
                audio_bytes=b"FAKE_MP3_BYTES",
                media_type="audio/mpeg",
                format=response_format,
                provider=provider or "edge",
                voice=voice or "zh-CN-XiaoxiaoNeural",
                latency_ms=123,
            ),
            [],
        )

    monkeypatch.setattr(TTSRegistry, "synthesize", fake_synthesize)

    out_file = tmp_path / "hello.mp3"
    code, out, err = _run_main(["speak", "hello world", "-o", str(out_file), "--json"], capsys)
    assert code == ExitCode.OK
    assert out_file.read_bytes() == b"FAKE_MP3_BYTES"
    payload = json.loads(out)
    assert payload["provider"] == "edge"
    assert payload["format"] == "mp3"
    assert payload["size_bytes"] == len(b"FAKE_MP3_BYTES")
    assert payload["output_path"] == str(out_file)
    assert "Saved" in err

    # Combining -o - and --json must fail cleanly with ExitCode.USAGE_ERROR and JSON on stderr
    code, out, err = _run_main(["speak", "hello world", "-o", "-", "--json"], capsys)
    assert code == ExitCode.USAGE_ERROR
    assert out == ""
    err_payload = json.loads(err)
    assert err_payload["ok"] is False
    assert err_payload["error"]["exit_code"] == int(ExitCode.USAGE_ERROR)
    assert err_payload["error"]["code"] == "conflicting_options"


def test_download_diarization_models_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seg = tmp_path / "seg.onnx"
    emb = tmp_path / "emb.onnx"
    seg.write_bytes(b"seg")
    emb.write_bytes(b"emb")

    def fake_download(*args: Any, **kwargs: Any) -> DiarizationModelPaths:
        return DiarizationModelPaths(model_dir=tmp_path, segmentation_model=seg, embedding_model=emb)

    import asr_hub.diarization.models as diar_models

    monkeypatch.setattr(diar_models, "download_diarization_models", fake_download)

    code, out, err = _run_main(["download-diarization-models", "--model-dir", str(tmp_path), "--json"], capsys)
    assert code == ExitCode.OK
    assert err == ""
    payload = json.loads(out)
    assert payload == {
        "model_dir": str(tmp_path),
        "segmentation_model": str(seg),
        "embedding_model": str(emb),
        "is_complete": True,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["--json"],
        ["transcribe", "--json"],
        ["transcribe", "a.wav", "--llm-mode", "invalid_mode", "--json"],
        ["speak", "hi", "--speed", "not-a-number", "--json"],
        ["providers", "--json", "--unknown-flag"],
        ["--json", "serve", "--port", "abc"],
    ],
)
def test_argparse_validation_errors_emit_json_to_stderr(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = _run_main(argv, capsys)
    assert code == ExitCode.USAGE_ERROR
    assert out == ""
    payload = json.loads(err)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "usage_error"
    assert payload["error"]["exit_code"] == int(ExitCode.USAGE_ERROR)
    assert payload["error"]["message"]


def test_semantic_exit_codes_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Exit 3: missing input audio file
    code, out, err = _run_main(["transcribe", str(tmp_path / "missing.wav"), "--json"], capsys)
    assert code == ExitCode.NOT_FOUND
    assert out == ""
    assert json.loads(err)["error"]["exit_code"] == 3

    # Exit 3: missing explicit --config file
    code, out, err = _run_main(["--config", str(tmp_path / "nope.json"), "providers", "--json"], capsys)
    assert code == ExitCode.NOT_FOUND
    assert out == ""
    assert json.loads(err)["error"]["code"] == "config_not_found"

    # Exit 2: corrupt explicit --config file
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("{not valid json", encoding="utf-8")
    code, out, err = _run_main(["--config", str(bad_cfg), "providers", "--json"], capsys)
    assert code == ExitCode.USAGE_ERROR
    assert out == ""
    assert json.loads(err)["error"]["code"] == "invalid_config"

    # Exit 2: custom llm mode without prompt
    wav_path = _make_wav_file(tmp_path / "ok.wav")
    code, out, err = _run_main(["transcribe", str(wav_path), "--llm-mode", "custom", "--json"], capsys)
    assert code == ExitCode.USAGE_ERROR
    assert out == ""
    assert json.loads(err)["error"]["code"] == "missing_llm_prompt"

    # Exit 2: invalid serve port
    code, out, err = _run_main(["serve", "--port", "70000", "--json"], capsys)
    assert code == ExitCode.USAGE_ERROR
    assert out == ""
    assert json.loads(err)["error"]["code"] == "invalid_port"

    # Exit 4: local-only when no local provider enabled
    code, out, err = _run_main(["transcribe", str(wav_path), "--local-only", "--json"], capsys)
    assert code == ExitCode.AUTH_OR_CONFIG_ERROR
    assert out == ""
    assert json.loads(err)["error"]["exit_code"] == 4

    # Exit 5: upstream/network error
    async def fake_timeout(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("upstream ASR timed out")

    monkeypatch.setattr(ProviderRegistry, "transcribe_single", fake_timeout)
    code, out, err = _run_main(["transcribe", str(wav_path), "--json"], capsys)
    assert code == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert out == ""
    assert json.loads(err)["error"]["exit_code"] == 5

    # Exit 1: audio decode / runtime error
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    code, out, err = _run_main(["transcribe", str(empty_wav), "--json"], capsys)
    assert code == ExitCode.RUNTIME_ERROR
    assert out == ""
    assert json.loads(err)["error"]["exit_code"] == 1


def test_exception_classification_matrix() -> None:
    req = httpx.Request("POST", "https://example.com/v1/audio")

    assert _classify_exception(RuntimeError("unexpected crash"))[0] == ExitCode.RUNTIME_ERROR
    assert _classify_exception(KeyError("unknown"))[0] == ExitCode.USAGE_ERROR
    assert _classify_exception(ValueError("bad speed"))[0] == ExitCode.USAGE_ERROR
    assert _classify_exception(FileNotFoundError("gone"))[0] == ExitCode.NOT_FOUND
    assert _classify_exception(LocalOnlyError())[0] == ExitCode.AUTH_OR_CONFIG_ERROR
    assert (
        _classify_exception(httpx.HTTPStatusError("unauth", request=req, response=httpx.Response(401, request=req)))[0]
        == ExitCode.AUTH_OR_CONFIG_ERROR
    )
    assert (
        _classify_exception(httpx.HTTPStatusError("bad gw", request=req, response=httpx.Response(502, request=req)))[0]
        == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    )
    assert _classify_exception(AudioConversionError("ffmpeg was not found in PATH"))[0] == ExitCode.AUTH_OR_CONFIG_ERROR
    assert _classify_exception(ConnectionError("reset"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(RuntimeError("All TTS providers failed: edge: boom"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(RuntimeError("All ASR providers failed (doubao: timeout)"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(RuntimeError("Baidu HTTP 500: internal server error"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(RuntimeError("Volcengine HTTP 504: gateway timeout"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(RuntimeError("OpenAI ASR HTTP 401: invalid token"))[0] == ExitCode.AUTH_OR_CONFIG_ERROR
    assert _classify_exception(RuntimeError("Set tts.openai_compat.enabled=true and base_url"))[0] == ExitCode.AUTH_OR_CONFIG_ERROR
    assert (
        _classify_exception(
            RuntimeError("Failed to download model.onnx from all sources: Downloaded file too small (1401 bytes < 500000)")
        )[0]
        == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    )
    assert (
        _classify_exception(RuntimeError("Doubao app_id=401734 websocket closed"))[0]
        == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    )
    assert (
        _classify_exception(urllib.error.HTTPError("https://example.com", 401, "Unauthorized", {}, None))[0]
        == ExitCode.AUTH_OR_CONFIG_ERROR
    )
    assert (
        _classify_exception(urllib.error.HTTPError("https://example.com", 503, "Unavailable", {}, None))[0]
        == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    )
    assert _classify_exception(urllib.error.URLError("dns lookup failed"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(socket.gaierror("nodename nor servname"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR
    assert _classify_exception(ssl.SSLError("certificate verify failed"))[0] == ExitCode.UPSTREAM_OR_NETWORK_ERROR


def test_unconfigured_explicit_tts_provider_exits_4(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = _run_main(["speak", "hello", "--provider", "openai_compat_tts", "--json"], capsys)
    assert code == ExitCode.AUTH_OR_CONFIG_ERROR
    assert out == ""
    err_payload = json.loads(err)
    assert err_payload["ok"] is False
    assert err_payload["error"]["exit_code"] == int(ExitCode.AUTH_OR_CONFIG_ERROR)


def test_stderr_uvicorn_log_config_and_help_examples(capsys: pytest.CaptureFixture[str]) -> None:
    log_cfg = _stderr_uvicorn_log_config()
    for handler in log_cfg["handlers"].values():
        if "stream" in handler:
            assert handler["stream"] == "ext://sys.stderr"

    parser = build_parser()
    root_help = parser.format_help()
    assert "Examples:" in root_help
    assert "uv run asr-hub transcribe sample.wav --json" in root_help
    assert "Exit codes:" in root_help
    for code in ("0", "1", "2", "3", "4", "5"):
        assert f"  {code}  " in root_help

    for subcmd in ("serve", "providers", "transcribe", "speak", "download-diarization-models"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([subcmd, "--help"])
        assert exc_info.value.code == 0
        help_text = capsys.readouterr().out
        assert "Examples:" in help_text
        assert f"uv run asr-hub {subcmd}" in help_text
