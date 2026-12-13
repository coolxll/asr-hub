"""CLI entry point for asr-hub."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import uvicorn

from asr_hub.audio import load_pcm_from_file
from asr_hub.config import ConfigManager
from asr_hub.exporter import EXPORT_MIME_TYPES, export_transcript
from asr_hub.glossary import parse_glossary
from asr_hub.llm.refiner import LLM_PRESETS, LLMRefiner
from asr_hub.providers.registry import ProviderRegistry
from asr_hub.server import create_app
from asr_hub.tts.base import MEDIA_TYPES
from asr_hub.tts.registry import TTSRegistry


def _cmd_serve(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager(config_path=Path(args.config).expanduser() if args.config else None)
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
    uvicorn.run(app, host=cfg_mgr.config.host, port=cfg_mgr.config.port, log_level="info")
    return 0


def _cmd_providers(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager(config_path=Path(args.config).expanduser() if args.config else None)
    reg = ProviderRegistry(cfg_mgr.config)
    items = reg.list_info()
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0
    for item in items:
        status = "OK" if item["available"] else "UNAVAILABLE"
        enabled = "enabled" if item["enabled"] else "disabled"
        print(f"{item['name']:<18} [{item['kind']:<6}] {status:<11} ({enabled})  {item['label']}")
        if not item["available"] and item["unavailable_reason"]:
            print(f"    -> {item['unavailable_reason']}")
    return 0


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
    audio_path = Path(args.audio_file).expanduser()
    if not audio_path.is_file():
        print(f"Error: file not found: {audio_path}", file=sys.stderr)
        return 1

    cfg_mgr = ConfigManager(config_path=Path(args.config).expanduser() if args.config else None)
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

    if args.json:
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
        output_text = json.dumps(payload, ensure_ascii=False, indent=2)
    elif args.format:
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
        output_text = export_transcript(record, args.format)
    elif args.timestamps and refined_text is None:
        output_text = _format_timestamped_text(segments, final_text)
    else:
        output_text = final_text

    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text + ("\n" if output_text and not output_text.endswith("\n") else ""), encoding="utf-8")
        print(f"Saved transcript to {out_path}", file=sys.stderr)
    else:
        print(output_text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="asr-hub", description="Cross-platform modular ASR hub")
    parser.add_argument("--config", help="Optional path to config.json")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start HTTP API and optional Web UI server")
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

    p_tx = sub.add_parser("transcribe", help="Transcribe a local audio/video file")
    p_tx.add_argument("audio_file", help="Path to audio or video file")
    p_tx.add_argument("--provider", default="auto", help="Provider name or 'auto' (default: auto)")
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
    p_tx.add_argument("--json", action="store_true", help="Print structured JSON output")

    p_prov = sub.add_parser("providers", help="List available ASR providers")
    p_prov.add_argument("--json", action="store_true", help="Print JSON output")

    p_speak = sub.add_parser("speak", help="Synthesize speech from text (TTS)")
    p_speak.add_argument("text", help="Text to synthesize into speech")
    p_speak.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output audio file path (default: speech.<format>, or '-' for stdout)",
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

    p_diar = sub.add_parser(
        "download-diarization-models",
        help="Download sherpa-onnx speaker diarization ONNX models (pyannote-seg + CAM++)",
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
    return parser


async def _run_speak(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager(config_path=Path(args.config).expanduser() if args.config else None)
    tts_reg = TTSRegistry(cfg_mgr.config)

    fmt = args.format
    if not fmt and args.output and args.output != "-":
        ext = Path(args.output).suffix.lstrip(".").lower()
        if ext in MEDIA_TYPES:
            fmt = ext
    fmt = fmt or "mp3"

    res, _ = await tts_reg.synthesize(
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
    return 0


def _cmd_download_diarization_models(args: argparse.Namespace) -> int:
    from asr_hub.diarization.models import download_diarization_models

    cfg_mgr = ConfigManager(config_path=Path(args.config).expanduser() if args.config else None)
    target_dir = Path(args.model_dir).expanduser() if args.model_dir else None
    paths = download_diarization_models(
        model_dir=target_dir,
        config=cfg_mgr.config.diarization,
        force=bool(args.force),
    )
    print(f"Diarization models ready in {paths.model_dir}:")
    print(f"  segmentation: {paths.segmentation_model}")
    print(f"  embedding:    {paths.embedding_model}")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        raise SystemExit(_cmd_serve(args))
    if args.command == "providers":
        raise SystemExit(_cmd_providers(args))
    if args.command == "transcribe":
        raise SystemExit(asyncio.run(_run_transcribe(args)))
    if args.command == "speak":
        raise SystemExit(asyncio.run(_run_speak(args)))
    if args.command == "download-diarization-models":
        raise SystemExit(_cmd_download_diarization_models(args))


if __name__ == "__main__":
    main()
