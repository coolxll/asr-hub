"""CLI entry point for asr-hub with Agent-First (AX) JSON, stderr, and exit-code contracts."""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import re
import socket
import ssl
import sys
import urllib.error
from collections.abc import Sequence
from enum import IntEnum
from pathlib import Path
from typing import Any, NoReturn

import httpx
import uvicorn
import uvicorn.config
from pydantic import ValidationError
from websockets.exceptions import WebSocketException

from asr_hub.audio import AudioConversionError, load_pcm_from_file
from asr_hub.config import AppConfig, ConfigManager, _deep_merge
from asr_hub.exporter import EXPORT_MIME_TYPES, export_transcript
from asr_hub.glossary import parse_glossary
from asr_hub.llm.refiner import LLM_PRESETS, LLMRefiner
from asr_hub.providers.registry import LocalOnlyError, ProviderRegistry
from asr_hub.server import create_app
from asr_hub.tts.base import MEDIA_TYPES
from asr_hub.tts.registry import TTSRegistry


class ExitCode(IntEnum):
    """Semantic CLI exit codes for deterministic automation and agent handling."""

    OK = 0
    RUNTIME_ERROR = 1
    USAGE_ERROR = 2
    NOT_FOUND = 3
    AUTH_OR_CONFIG_ERROR = 4
    UPSTREAM_OR_NETWORK_ERROR = 5


class _CLIError(Exception):
    """Structured CLI error mapped directly to a semantic exit code."""

    def __init__(
        self,
        exit_code: ExitCode,
        code: str,
        message: str,
        *,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.code = code
        self.message = message
        self.hint = hint


def _argv_wants_json(argv: Sequence[str] | None) -> bool:
    tokens = list(sys.argv[1:] if argv is None else argv)
    for tok in tokens:
        if tok == "--":
            break
        if tok == "--json":
            return True
    return False


def _emit_error(
    exit_code: ExitCode,
    code: str,
    message: str,
    *,
    json_mode: bool,
    hint: str | None = None,
) -> None:
    """Emit errors strictly to stderr (structured JSON when --json is active)."""
    if json_mode:
        err: dict[str, Any] = {
            "code": code,
            "exit_code": int(exit_code),
            "message": message,
        }
        if hint:
            err["hint"] = hint
        print(json.dumps({"ok": False, "error": err}, ensure_ascii=False), file=sys.stderr)
        return

    print(f"Error [{code}] (exit {int(exit_code)}): {message}", file=sys.stderr)
    if hint:
        print(f"Hint: {hint}", file=sys.stderr)


_HTTP_AUTH_RE = re.compile(r"\b(?:http|status(?:[_ ]code)?)\s*[:=]?\s*(?:401|403)\b")
_HTTP_UPSTREAM_RE = re.compile(
    r"\b(?:http|status(?:[_ ]code)?)\s*[:=]?\s*(?:429|5\d\d)\b"
    r"|\b(?:429\s+too\s+many|502\s+bad\s+gateway|503\s+service|504\s+gateway)\b"
)


def _classify_exception(exc: Exception) -> tuple[ExitCode, str, str, str | None]:
    """Map runtime exceptions to (ExitCode, error_code, message, optional_hint)."""
    if isinstance(exc, _CLIError):
        return exc.exit_code, exc.code, exc.message, exc.hint

    msg = str(exc).strip() or exc.__class__.__name__
    lower = msg.lower()

    if isinstance(exc, FileNotFoundError):
        return ExitCode.NOT_FOUND, "not_found", msg, None
    if isinstance(exc, PermissionError):
        return ExitCode.AUTH_OR_CONFIG_ERROR, "permission_denied", msg, None
    if isinstance(exc, KeyError):
        clean_msg = exc.args[0] if exc.args and isinstance(exc.args[0], str) else msg
        return ExitCode.USAGE_ERROR, "invalid_provider", clean_msg, "Run 'asr-hub providers --json' to list valid providers."
    if isinstance(exc, (ValueError, ValidationError)):
        return ExitCode.USAGE_ERROR, "validation_error", msg, None
    if isinstance(exc, LocalOnlyError):
        return ExitCode.AUTH_OR_CONFIG_ERROR, "provider_unavailable", msg, None
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if status in (401, 403):
            return ExitCode.AUTH_OR_CONFIG_ERROR, "auth_error", msg, None
        if status == 404:
            return ExitCode.NOT_FOUND, "not_found", msg, None
        if status in (400, 422):
            return ExitCode.USAGE_ERROR, "invalid_request", msg, None
        return ExitCode.UPSTREAM_OR_NETWORK_ERROR, "upstream_error", msg, None
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code in (401, 403):
            return ExitCode.AUTH_OR_CONFIG_ERROR, "auth_error", msg, None
        if exc.code == 404:
            return ExitCode.NOT_FOUND, "not_found", msg, None
        if exc.code in (400, 422):
            return ExitCode.USAGE_ERROR, "invalid_request", msg, None
        return ExitCode.UPSTREAM_OR_NETWORK_ERROR, "upstream_error", msg, None
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            ConnectionError,
            socket.gaierror,
            ssl.SSLError,
            urllib.error.URLError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.HTTPError,
            WebSocketException,
        ),
    ):
        return ExitCode.UPSTREAM_OR_NETWORK_ERROR, "network_error", msg, None
    if isinstance(exc, AudioConversionError):
        if "not found in path" in lower:
            return ExitCode.AUTH_OR_CONFIG_ERROR, "dependency_missing", msg, None
        if "not found" in lower:
            return ExitCode.NOT_FOUND, "file_not_found", msg, None
        return ExitCode.RUNTIME_ERROR, "audio_error", msg, None
    if isinstance(exc, RuntimeError):
        aggregate_upstream_markers = (
            "all asr providers failed",
            "failed across all providers",
            "all tts providers failed",
            "failed to download",
        )
        if any(marker in lower for marker in aggregate_upstream_markers):
            return ExitCode.UPSTREAM_OR_NETWORK_ERROR, "upstream_error", msg, None

        auth_config_markers = (
            "is unavailable",
            "not configured",
            "no enabled and available",
            "no available tts",
            "api_key",
            "api key",
            "access_token",
            "unauthorized",
            "forbidden",
            "not installed",
            "requires 'ffmpeg'",
            "libopus",
            "disabled",
            "set tts.",
            "model_path",
            "voices_path",
        )
        if _HTTP_AUTH_RE.search(lower) or any(marker in lower for marker in auth_config_markers):
            return ExitCode.AUTH_OR_CONFIG_ERROR, "config_or_auth_error", msg, None

        upstream_markers = (
            "timed out",
            "timeout",
            "connection",
            "websocket",
            "upstream",
        )
        if _HTTP_UPSTREAM_RE.search(lower) or any(marker in lower for marker in upstream_markers):
            return ExitCode.UPSTREAM_OR_NETWORK_ERROR, "upstream_error", msg, None
        return ExitCode.RUNTIME_ERROR, "runtime_error", msg, None

    return ExitCode.RUNTIME_ERROR, "runtime_error", msg, None


class _AXArgumentParser(argparse.ArgumentParser):
    """ArgumentParser emitting structured JSON errors to stderr in --json mode."""

    def __init__(
        self,
        *args: Any,
        ax_state: dict[str, bool] | None = None,
        is_root: bool = False,
        **kwargs: Any,
    ) -> None:
        self._ax_state = ax_state if ax_state is not None else {"json": False}
        self._is_root = is_root
        super().__init__(*args, **kwargs)

    def parse_known_args(
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> tuple[argparse.Namespace, list[str]]:
        if self._is_root:
            self._ax_state["json"] = self._ax_state.get("force_json", False) or _argv_wants_json(args)
        return super().parse_known_args(args, namespace)

    def error(self, message: str) -> NoReturn:
        if self._ax_state.get("json"):
            _emit_error(
                ExitCode.USAGE_ERROR,
                "usage_error",
                message,
                json_mode=True,
                hint="Run with --help to inspect valid arguments and copyable examples.",
            )
            self.exit(int(ExitCode.USAGE_ERROR))
        self.print_usage(sys.stderr)
        self.exit(int(ExitCode.USAGE_ERROR), f"{self.prog}: error: {message}\n")


def _load_config_manager(config_arg: str | None) -> ConfigManager:
    """Load ConfigManager; validate explicit --config path strictly."""
    if not config_arg:
        return ConfigManager()

    cfg_path = Path(config_arg).expanduser()
    if not cfg_path.is_file():
        raise _CLIError(
            ExitCode.NOT_FOUND,
            "config_not_found",
            f"Config file not found: {cfg_path}",
        )
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "invalid_config",
            f"Failed to parse config file {cfg_path}: {exc}",
        ) from exc
    if not isinstance(raw, dict):
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "invalid_config",
            f"Config file {cfg_path} must contain a JSON object.",
        )
    try:
        merged = _deep_merge(AppConfig().model_dump(), raw)
        cfg = AppConfig.model_validate(merged)
    except (ValueError, ValidationError) as exc:
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "invalid_config",
            f"Invalid configuration in {cfg_path}: {exc}",
        ) from exc
    return ConfigManager(config=cfg, config_path=cfg_path)


def _stderr_uvicorn_log_config() -> dict[str, Any]:
    """Return a uvicorn logging config that routes both error and access logs to stderr."""
    cfg = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    for handler in cfg.get("handlers", {}).values():
        if isinstance(handler, dict) and "stream" in handler:
            handler["stream"] = "ext://sys.stderr"
    return cfg


def _cmd_serve(args: argparse.Namespace) -> int:
    if args.port is not None and not (1 <= args.port <= 65535):
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "invalid_port",
            f"Invalid --port {args.port}: must be between 1 and 65535.",
        )

    cfg_mgr = _load_config_manager(args.config)
    patch: dict[str, object] = {}
    if args.host:
        patch["host"] = args.host
    if args.port:
        patch["port"] = args.port
    if args.no_ui:
        patch["enable_ui"] = False
    if args.no_asr:
        patch["enable_asr"] = False
    if args.no_tts:
        patch["enable_tts"] = False
    if args.providers:
        patch["enabled_providers"] = [p.strip() for p in args.providers.split(",") if p.strip()]
    if patch:
        cfg_mgr.update(patch, persist=False)

    app = create_app(config_manager=cfg_mgr)
    uvicorn.run(
        app,
        host=cfg_mgr.config.host,
        port=cfg_mgr.config.port,
        log_level="info",
        log_config=_stderr_uvicorn_log_config(),
    )
    return int(ExitCode.OK)


def _cmd_providers(args: argparse.Namespace) -> int:
    cfg_mgr = _load_config_manager(args.config)
    if args.tts:
        items = TTSRegistry(cfg_mgr.config).list_info()
    else:
        items = ProviderRegistry(cfg_mgr.config).list_info()

    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return int(ExitCode.OK)

    for item in items:
        status = "OK" if item["available"] else "UNAVAILABLE"
        enabled = "enabled" if item["enabled"] else "disabled"
        print(f"{item['name']:<22} [{item['kind']:<6}] {status:<11} ({enabled})  {item['label']}")
        if not item["available"] and item["unavailable_reason"]:
            print(f"    -> {item['unavailable_reason']}")
    return int(ExitCode.OK)


def _format_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _format_timestamped_text(segments: list[dict[str, object]], fallback_text: str) -> str:
    if not segments:
        return f"[00:00] {fallback_text}" if fallback_text else ""
    lines: list[str] = []
    for seg in segments:
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        ts = _format_ts(float(seg.get("start_s") or 0.0))
        lines.append(f"[{ts}] {text}")
    return "\n\n".join(lines)


async def _run_transcribe(args: argparse.Namespace) -> int:
    if args.llm_mode == "custom" and not (args.llm_prompt and args.llm_prompt.strip()):
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "missing_llm_prompt",
            "--llm-prompt is required when --llm-mode=custom.",
        )

    audio_path = Path(args.audio_file).expanduser()
    if not audio_path.is_file():
        raise _CLIError(
            ExitCode.NOT_FOUND,
            "file_not_found",
            f"Audio file not found: {audio_path}",
        )

    cfg_mgr = _load_config_manager(args.config)
    reg = ProviderRegistry(cfg_mgr.config)
    refiner = LLMRefiner(cfg_mgr.config.llm)

    normalized = load_pcm_from_file(audio_path)

    def on_progress(done: int, total: int, seg: dict[str, object]) -> None:
        start_s = float(seg.get("start_s") or 0.0)
        end_s = float(seg.get("end_s") or 0.0)
        prov = str(seg.get("provider") or "")
        print(
            f"[{done}/{total}] {_format_ts(start_s)}-{_format_ts(end_s)} ({prov})",
            file=sys.stderr,
            flush=True,
        )

    res, attempts = await reg.transcribe_single(
        normalized.pcm,
        provider_name=args.provider,
        on_progress=on_progress,
        local_only=bool(args.local_only),
    )

    refined_text = None
    llm_model = ""
    if args.llm_mode != "none" and res.text:
        glossary_terms = parse_glossary(cfg_mgr.config.glossary).prompt_terms or None
        ref = await refiner.refine(
            res.text,
            mode=args.llm_mode,
            custom_prompt=args.llm_prompt,
            glossary_terms=glossary_terms,
        )
        refined_text = ref.text
        llm_model = ref.model

    final_text = refined_text if refined_text is not None else res.text
    segments = res.extra.get("segments") or []

    payload: dict[str, object] = {
        "provider": res.provider,
        "duration_seconds": round(normalized.duration_seconds, 3),
        "latency_ms": res.latency_ms,
        "text": final_text,
        "raw_text": res.text,
        "refined_text": refined_text,
        "fallback_attempts": attempts,
    }
    if res.extra.get("chunks"):
        payload["chunks"] = res.extra["chunks"]
        payload["segments"] = segments

    if args.format:
        record: dict[str, object] = {
            "filename": audio_path.name,
            "duration_seconds": round(normalized.duration_seconds, 3),
            "provider": res.provider,
            "mode": "single",
            "text": final_text,
            "raw_text": res.text,
            "refined_text": refined_text or "",
            "llm_mode": args.llm_mode,
            "llm_model": llm_model,
            "segments": segments,
        }
        rendered_text = export_transcript(record, args.format)
    elif args.timestamps and refined_text is None:
        rendered_text = _format_timestamped_text(segments, final_text)
    else:
        rendered_text = final_text

    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        file_content = (
            json.dumps(payload, ensure_ascii=False, indent=2)
            if (args.json and not args.format)
            else rendered_text
        )
        out_path.write_text(
            file_content + ("\n" if file_content and not file_content.endswith("\n") else ""),
            encoding="utf-8",
        )
        print(f"Saved transcript to {out_path}", file=sys.stderr)
        if args.json:
            payload["output_path"] = str(out_path)
            if args.format:
                payload["format"] = args.format
            print(json.dumps(payload, ensure_ascii=False, indent=2))
    elif args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(rendered_text)
    return int(ExitCode.OK)


async def _run_speak(args: argparse.Namespace) -> int:
    if args.output == "-" and args.json:
        raise _CLIError(
            ExitCode.USAGE_ERROR,
            "conflicting_options",
            "Cannot combine --output '-' (binary stdout) with --json.",
            hint="Pass a file path via -o speech.mp3 when using --json.",
        )

    cfg_mgr = _load_config_manager(args.config)
    tts_reg = TTSRegistry(cfg_mgr.config)

    fmt = args.format
    if not fmt and args.output and args.output != "-":
        ext = Path(args.output).suffix.lstrip(".").lower()
        if ext in MEDIA_TYPES:
            fmt = ext
    fmt = fmt or "mp3"

    res, attempts = await tts_reg.synthesize(
        text=args.text,
        provider=args.provider,
        voice=args.voice,
        speed=args.speed,
        response_format=fmt,
    )

    if args.output == "-":
        sys.stdout.buffer.write(res.audio_bytes)
        sys.stdout.buffer.flush()
    else:
        out_path = Path(args.output or f"speech.{res.format}").expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(res.audio_bytes)
        print(
            f"Saved {len(res.audio_bytes)} bytes ({res.format}) to {out_path} "
            f"[provider={res.provider}, voice={res.voice}, latency={res.latency_ms}ms]",
            file=sys.stderr,
        )
        if args.json:
            payload = {
                "provider": res.provider,
                "voice": res.voice,
                "format": res.format,
                "media_type": res.media_type,
                "size_bytes": len(res.audio_bytes),
                "latency_ms": res.latency_ms,
                "output_path": str(out_path),
                "fallback_attempts": attempts,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
    return int(ExitCode.OK)


def _cmd_download_diarization_models(args: argparse.Namespace) -> int:
    from asr_hub.diarization.models import download_diarization_models

    cfg_mgr = _load_config_manager(args.config)
    target_dir = Path(args.model_dir).expanduser() if args.model_dir else None
    paths = download_diarization_models(
        model_dir=target_dir,
        config=cfg_mgr.config.diarization,
        force=bool(args.force),
    )
    if args.json:
        payload = {
            "model_dir": str(paths.model_dir),
            "segmentation_model": str(paths.segmentation_model) if paths.segmentation_model else None,
            "embedding_model": str(paths.embedding_model) if paths.embedding_model else None,
            "is_complete": paths.is_complete,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return int(ExitCode.OK)

    print(f"Diarization models ready in {paths.model_dir}:")
    print(f"  segmentation: {paths.segmentation_model}")
    print(f"  embedding:    {paths.embedding_model}")
    return int(ExitCode.OK)


def _add_common_subparser_flags(subparser: argparse.ArgumentParser) -> None:
    subparser.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Optional path to config.json",
    )
    subparser.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print structured JSON to stdout (errors as JSON to stderr)",
    )


def build_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:
    ax_state: dict[str, bool] = {"json": json_errors, "force_json": json_errors}

    def _subparser_factory(**kwargs: Any) -> _AXArgumentParser:
        kwargs.setdefault("formatter_class", argparse.RawDescriptionHelpFormatter)
        return _AXArgumentParser(ax_state=ax_state, **kwargs)

    root_epilog = (
        "Examples:\n"
        "  uv run asr-hub providers --json\n"
        "  uv run asr-hub providers --tts --json\n"
        "  uv run asr-hub transcribe sample.wav --json\n"
        "  uv run asr-hub transcribe sample.m4a --provider doubao --llm-mode polish --json\n"
        '  uv run asr-hub speak "Hello from asr-hub" -o hello.mp3 --json\n'
        "  uv run asr-hub download-diarization-models --json\n"
        "  uv run asr-hub serve --no-ui --host 127.0.0.1 --port 8765\n"
        "\n"
        "Exit codes:\n"
        "  0  Success\n"
        "  1  Runtime or audio conversion error\n"
        "  2  Usage, argument, or validation error\n"
        "  3  Input file or resource not found\n"
        "  4  Authentication, config, or provider availability error\n"
        "  5  Upstream API, network, or timeout error"
    )
    parser = _AXArgumentParser(
        prog="asr-hub",
        description="Cross-platform modular ASR & TTS hub",
        epilog=root_epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        ax_state=ax_state,
        is_root=True,
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Print structured JSON to stdout (errors as JSON to stderr)",
    )
    sub = parser.add_subparsers(
        dest="command",
        required=True,
        parser_class=_subparser_factory,
    )

    p_serve = sub.add_parser(
        "serve",
        help="Start HTTP API and optional Web UI server",
        epilog=(
            "Examples:\n"
            "  uv run asr-hub serve\n"
            "  uv run asr-hub serve --no-ui --host 127.0.0.1 --port 8765\n"
            "  uv run asr-hub serve --no-ui --providers doubao,wetype,qwen"
        ),
    )
    p_serve.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8765)")
    p_serve.add_argument("--no-ui", action="store_true", help="Disable Web UI (API only)")
    p_serve.add_argument("--no-asr", action="store_true", help="Disable ASR module")
    p_serve.add_argument("--no-tts", action="store_true", help="Disable TTS module")
    p_serve.add_argument(
        "--providers",
        default=None,
        help="Comma-separated enabled providers in fallback priority order",
    )
    _add_common_subparser_flags(p_serve)

    p_tx = sub.add_parser(
        "transcribe",
        help="Transcribe a local audio/video file",
        epilog=(
            "Examples:\n"
            "  uv run asr-hub transcribe sample.wav --json\n"
            "  uv run asr-hub transcribe sample.m4a --provider doubao --llm-mode polish --json\n"
            "  uv run asr-hub transcribe meeting.wav --format srt -o meeting.srt --json"
        ),
    )
    p_tx.add_argument("audio_file", help="Path to audio or video file")
    p_tx.add_argument("--provider", default="auto", help="Provider name or 'auto' (default: auto)")
    p_tx.add_argument(
        "--local-only",
        action="store_true",
        help="Restrict transcription to enabled local offline ASR providers",
    )
    p_tx.add_argument(
        "--llm-mode",
        default="none",
        choices=list(LLM_PRESETS.keys()),
        help="Optional LLM post-processing mode",
    )
    p_tx.add_argument("--llm-prompt", default=None, help="Custom prompt when --llm-mode=custom")
    p_tx.add_argument("-o", "--output", default=None, help="Write transcript output to file")
    p_tx.add_argument(
        "--format",
        default=None,
        choices=list(EXPORT_MIME_TYPES.keys()),
        help="Export transcript format: txt, md, srt, vtt",
    )
    p_tx.add_argument(
        "--timestamps",
        action="store_true",
        help="Format chunked transcript as [MM:SS] timestamped paragraphs",
    )
    _add_common_subparser_flags(p_tx)

    p_prov = sub.add_parser(
        "providers",
        help="List available ASR (or TTS) providers",
        epilog=(
            "Examples:\n"
            "  uv run asr-hub providers --json\n"
            "  uv run asr-hub providers --tts --json"
        ),
    )
    p_prov.add_argument(
        "--tts",
        action="store_true",
        help="List TTS providers instead of ASR providers",
    )
    _add_common_subparser_flags(p_prov)

    p_speak = sub.add_parser(
        "speak",
        help="Synthesize speech from text (TTS)",
        epilog=(
            "Examples:\n"
            '  uv run asr-hub speak "Hello from asr-hub" -o hello.mp3 --json\n'
            '  uv run asr-hub speak "你好世界" --provider edge --voice zh-CN-YunxiNeural -o out.mp3 --json\n'
            '  uv run asr-hub speak "Stream to stdout" -o - --format wav > out.wav'
        ),
    )
    p_speak.add_argument("text", help="Text to synthesize into speech")
    p_speak.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output audio file path (default: speech.<format>, or '-' for binary stdout)",
    )
    p_speak.add_argument(
        "--provider",
        default=None,
        help="TTS provider name or 'auto' (default: config tts.default_provider)",
    )
    p_speak.add_argument(
        "--voice",
        default=None,
        help="Voice ID or OpenAI alias (alloy/echo/onyx/nova/shimmer/fable)",
    )
    p_speak.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech speed multiplier (0.25 - 4.0, default: 1.0)",
    )
    p_speak.add_argument(
        "--format",
        default=None,
        choices=list(MEDIA_TYPES.keys()),
        help="Output audio format (default: inferred from -o extension or mp3)",
    )
    _add_common_subparser_flags(p_speak)

    p_diar = sub.add_parser(
        "download-diarization-models",
        help="Download sherpa-onnx speaker diarization ONNX models (pyannote-seg + CAM++)",
        epilog=(
            "Examples:\n"
            "  uv run asr-hub download-diarization-models --json\n"
            "  uv run asr-hub download-diarization-models --model-dir ~/.cache/asr-hub/diarization --force --json"
        ),
    )
    p_diar.add_argument(
        "--model-dir",
        default=None,
        help="Target directory (default: config diarization.model_dir or ~/.cache/asr-hub/diarization)",
    )
    p_diar.add_argument(
        "--force",
        action="store_true",
        help="Re-download models even if already present",
    )
    _add_common_subparser_flags(p_diar)
    return parser


def main(argv: list[str] | None = None) -> None:
    json_mode = _argv_wants_json(argv)
    parser = build_parser(json_errors=json_mode)
    args = parser.parse_args(argv)
    json_mode = bool(getattr(args, "json", json_mode))

    try:
        if args.command == "serve":
            code = _cmd_serve(args)
        elif args.command == "providers":
            code = _cmd_providers(args)
        elif args.command == "transcribe":
            code = asyncio.run(_run_transcribe(args))
        elif args.command == "speak":
            code = asyncio.run(_run_speak(args))
        elif args.command == "download-diarization-models":
            code = _cmd_download_diarization_models(args)
        else:
            raise _CLIError(ExitCode.USAGE_ERROR, "unknown_command", f"Unknown command: {args.command}")
    except KeyboardInterrupt:
        _emit_error(ExitCode.RUNTIME_ERROR, "interrupted", "Interrupted by user.", json_mode=json_mode)
        raise SystemExit(130) from None
    except Exception as exc:
        exit_code, err_code, message, hint = _classify_exception(exc)
        _emit_error(exit_code, err_code, message, json_mode=json_mode, hint=hint)
        raise SystemExit(int(exit_code)) from None

    raise SystemExit(code)


if __name__ == "__main__":
    main()
