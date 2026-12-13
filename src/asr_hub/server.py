"""FastAPI server for asr-hub (OpenAI-compatible + extended API + async jobs/SSE + Web UI)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import queue
import threading
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel

from asr_hub import __version__
from asr_hub.audio import AudioConversionError, normalize_audio
from asr_hub.config import AppConfig, ConfigManager
from asr_hub.diarization import (
    BaseDiarizer,
    BaseSpeakerEmbedder,
    DiarizedSegment,
    SherpaOnnxDiarizer,
    SherpaOnnxSpeakerEmbedder,
    SpeakerSessionStore,
    resolve_diarization_model_dir,
    slice_pcm,
    summarize_speakers,
)
from asr_hub.exporter import EXPORT_MIME_TYPES, export_transcript
from asr_hub.glossary import apply_glossary_replacements, parse_glossary
from asr_hub.history import HistoryStore
from asr_hub.jobs import JobManager, call_refiner
from asr_hub.llm.refiner import LLM_PRESETS, LLMRefiner
from asr_hub.providers.base import ASRResult
from asr_hub.providers.registry import LocalOnlyError, ProviderRegistry, _join_chunk_texts
from asr_hub.tts.registry import TTSRegistry

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RefineRequest(BaseModel):
    llm_mode: str = "polish"
    llm_prompt: str | None = None


class OpenAISpeechRequest(BaseModel):
    model: str = "tts-1"
    input: str
    voice: str = "alloy"
    response_format: str = "mp3"
    speed: float = 1.0


class TTSSynthesizeRequest(BaseModel):
    text: str
    provider: str | None = None
    voice: str | None = None
    speed: float = 1.0
    response_format: str = "mp3"
    return_base64: bool = False


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _is_all_empty_fallback_error(exc: Exception) -> bool:
    """Return True if transcribe_single(auto) failed only because every provider returned empty text."""
    msg = str(exc)
    prefix = "All ASR providers failed ("
    if not (msg.startswith(prefix) and msg.endswith(")")):
        return False
    inner = msg[len(prefix) : -1]
    parts = [part.strip() for part in inner.split(";") if part.strip()]
    return bool(parts) and all(part.endswith(": Empty transcription result") for part in parts)


def create_app(
    config_manager: ConfigManager | None = None,
    registry: ProviderRegistry | None = None,
    refiner: LLMRefiner | None = None,
    history_store: HistoryStore | None = None,
    job_manager: JobManager | None = None,
    tts_registry: TTSRegistry | None = None,
    diarizer: BaseDiarizer | None = None,
    embedder: BaseSpeakerEmbedder | None = None,
    session_store: SpeakerSessionStore | None = None,
) -> FastAPI:
    cfg_mgr = config_manager or ConfigManager()
    prov_reg = registry or ProviderRegistry(cfg_mgr.config)
    tts_reg = tts_registry or TTSRegistry(cfg_mgr.config)
    llm_refiner = refiner or LLMRefiner(cfg_mgr.config.llm)
    hist_store = history_store or HistoryStore(cfg_mgr.config.resolved_db_path(cfg_mgr.config_path))
    diar_engine: BaseDiarizer = diarizer or SherpaOnnxDiarizer(cfg_mgr.config.diarization)
    spk_embedder: BaseSpeakerEmbedder = embedder or SherpaOnnxSpeakerEmbedder(cfg_mgr.config.diarization)
    spk_sessions: SpeakerSessionStore = session_store or SpeakerSessionStore(cfg_mgr.config.diarization)
    jobs_mgr = job_manager or JobManager(
        cfg_mgr,
        prov_reg,
        llm_refiner,
        hist_store,
        diarizer=diar_engine,
        embedder=spk_embedder,
        session_store=spk_sessions,
    )

    app = FastAPI(
        title="asr-hub",
        version=__version__,
        description="Modular cross-platform ASR & TTS hub with OpenAI-compatible APIs and optional LLM post-processing.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.config_manager = cfg_mgr
    app.state.registry = prov_reg
    app.state.tts_registry = tts_reg
    app.state.refiner = llm_refiner
    app.state.history_store = hist_store
    app.state.job_manager = jobs_mgr
    app.state.diarizer = diar_engine
    app.state.embedder = spk_embedder
    app.state.session_store = spk_sessions

    def _diarization_capabilities() -> dict[str, Any]:
        diar_cfg = cfg_mgr.config.diarization
        diar_ok, diar_reason = diar_engine.is_available()
        emb_ok, emb_reason = spk_embedder.is_available()
        enabled = bool(diar_cfg.enabled)
        available = bool(enabled and diar_ok)
        online_supported = bool(enabled and diar_cfg.online_enabled and emb_ok)
        reason: str | None = None
        if not enabled:
            reason = "Diarization is disabled in config (set ASR_HUB_DIARIZATION__ENABLED=true)."
        elif not diar_ok:
            reason = diar_reason
        elif diar_cfg.online_enabled and not emb_ok:
            reason = emb_reason
        return {
            "engine": diar_cfg.engine,
            "enabled": enabled,
            "available": available,
            "online_supported": online_supported,
            "reason": reason,
            "model_dir": str(resolve_diarization_model_dir(diar_cfg)),
            "active_sessions": spk_sessions.active_session_count(),
        }

    async def _transcribe_with_online_diarization(
        pcm: bytes,
        duration_s: float,
        *,
        provider_name: str,
        local_only: bool,
        session_id: str | None,
        track: str,
        num_speakers: int | None,
        max_speakers: int | None,
    ) -> tuple[str, str, int, list[dict[str, Any]], list[dict[str, str]]]:
        diar_cfg = cfg_mgr.config.diarization
        if not diar_cfg.enabled:
            raise HTTPException(
                status_code=503,
                detail="Speaker diarization is disabled. Enable it via ASR_HUB_DIARIZATION__ENABLED=true.",
            )
        emb_ok, emb_reason = spk_embedder.is_available()
        diar_ok, diar_reason = diar_engine.is_available()
        if not emb_ok and not diar_ok:
            raise HTTPException(
                status_code=503,
                detail=emb_reason
                or diar_reason
                or "Speaker diarization is unavailable. Install 'asr-hub[diarize]' and download models.",
            )

        effective_max = max_speakers or num_speakers
        turns = await asyncio.to_thread(
            spk_sessions.identify_chunk,
            pcm,
            session_id=session_id,
            track=track or "default",
            sample_rate=16000,
            embedder=spk_embedder,
            diarizer=diar_engine if diar_ok else None,
            max_speakers=effective_max,
        )
        if not turns:
            res, attempts = await prov_reg.transcribe_single(
                pcm,
                provider_name=provider_name,
                local_only=local_only,
            )
            seg = DiarizedSegment(
                index=0,
                start_s=0.0,
                end_s=round(duration_s, 3),
                speaker_id="SPEAKER_01",
                text=res.text,
                provider=res.provider,
                speaker_confidence="low",
            ).to_dict()
            return res.text, res.provider, res.latency_ms, [seg], attempts

        if len(turns) == 1:
            turn = turns[0]
            res, attempts = await prov_reg.transcribe_single(
                pcm,
                provider_name=provider_name,
                local_only=local_only,
            )
            seg = DiarizedSegment(
                index=0,
                start_s=turn.start_s,
                end_s=turn.end_s,
                speaker_id=turn.speaker_id,
                speaker_name=turn.speaker_name,
                speaker_confidence=turn.confidence,
                text=res.text,
                provider=res.provider,
            ).to_dict()
            return res.text, res.provider, res.latency_ms, [seg], attempts

        # Intra-chunk multi-speaker split
        segments: list[dict[str, Any]] = []
        all_attempts: list[dict[str, str]] = []
        total_latency_ms = 0
        primary_provider = provider_name
        for idx, turn in enumerate(turns):
            sub_pcm = slice_pcm(pcm, turn.start_s, turn.end_s, sample_rate=16000)
            if not sub_pcm:
                continue
            res, attempts = await prov_reg.transcribe_single(
                sub_pcm,
                provider_name=provider_name,
                local_only=local_only,
            )
            all_attempts.extend(attempts)
            total_latency_ms += res.latency_ms
            primary_provider = res.provider
            segments.append(
                DiarizedSegment(
                    index=idx,
                    start_s=turn.start_s,
                    end_s=turn.end_s,
                    speaker_id=turn.speaker_id,
                    speaker_name=turn.speaker_name,
                    speaker_confidence=turn.confidence,
                    text=res.text.strip(),
                    provider=res.provider,
                ).to_dict()
            )
        combined_text = _join_chunk_texts([str(s["text"]) for s in segments])
        return combined_text, primary_provider, total_latency_ms, segments, all_attempts

    def _require_asr() -> None:
        if not cfg_mgr.config.enable_asr:
            raise HTTPException(status_code=404, detail="ASR module is disabled.")

    async def _read_upload_bytes(upload: UploadFile) -> bytes:
        max_bytes = cfg_mgr.config.max_upload_mb * 1024 * 1024
        raw = await upload.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
        if len(raw) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds max_upload_mb ({cfg_mgr.config.max_upload_mb} MB).",
            )
        return raw

    async def _read_and_normalize(upload: UploadFile) -> tuple[bytes, float, str, int]:
        raw = await _read_upload_bytes(upload)
        sha256 = hashlib.sha256(raw).hexdigest()
        try:
            normalized = await asyncio.to_thread(normalize_audio, raw, upload.filename)
        except AudioConversionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return normalized.pcm, normalized.duration_seconds, sha256, len(raw)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        diar = _diarization_capabilities()
        return {
            "status": "ok",
            "version": __version__,
            "ui_enabled": cfg_mgr.config.enable_ui,
            "asr_enabled": cfg_mgr.config.enable_asr,
            "tts_enabled": cfg_mgr.config.enable_tts,
            "streaming_ws": cfg_mgr.config.enable_asr,
            "llm_configured": llm_refiner.is_configured(),
            "enabled_providers": cfg_mgr.config.enabled_providers,
            "enabled_tts_providers": cfg_mgr.config.tts.enabled_providers,
            "diarization_enabled": diar["enabled"],
            "diarization_available": diar["available"],
            "diarization_engine": diar["engine"],
            "diarization_online_supported": diar["online_supported"],
            "voiceprint_profiles_count": 0,
        }

    @app.get("/api/diarization/status")
    async def diarization_status() -> dict[str, Any]:
        return _diarization_capabilities()

    @app.delete("/api/diarization/sessions/{session_id}")
    async def delete_diarization_session(session_id: str) -> dict[str, Any]:
        removed = spk_sessions.delete_session(session_id)
        return {"ok": True, "removed": removed}

    @app.get("/api/providers", dependencies=[Depends(_require_asr)])
    async def list_providers() -> dict[str, Any]:
        return {
            "default_provider": cfg_mgr.config.default_provider,
            "enabled_providers": cfg_mgr.config.enabled_providers,
            "max_upload_mb": cfg_mgr.config.max_upload_mb,
            "providers": prov_reg.list_info(),
            "llm_presets": {k: {"label": v["label"]} for k, v in LLM_PRESETS.items()},
            "llm_configured": llm_refiner.is_configured(),
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return cfg_mgr.get_public()

    @app.put("/api/config")
    async def update_config(patch: dict[str, Any]) -> dict[str, Any]:
        try:
            updated: AppConfig = cfg_mgr.update(patch, persist=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid config update: {exc}") from exc
        prov_reg.sync_config(updated)
        tts_reg.sync_config(updated)
        llm_refiner.config = updated.llm
        if hasattr(diar_engine, "config"):
            diar_engine.config = updated.diarization  # type: ignore[attr-defined]
        if hasattr(spk_embedder, "config"):
            spk_embedder.config = updated.diarization  # type: ignore[attr-defined]
        spk_sessions.config = updated.diarization
        return cfg_mgr.get_public()

    @app.post("/api/transcribe", dependencies=[Depends(_require_asr)])
    async def api_transcribe(
        file: UploadFile = File(...),
        provider: str = Form("auto"),
        providers: str | None = Form(None),
        llm_mode: str = Form("none"),
        llm_prompt: str | None = Form(None),
        diarize: bool = Form(False),
        session_id: str | None = Form(None),
        track: str = Form("default"),
        local_only: bool = Form(False),
        num_speakers: int | None = Form(None),
        max_speakers: int | None = Form(None),
    ) -> dict[str, Any]:
        pcm, duration_s, file_sha256, file_size = await _read_and_normalize(file)
        glossary_terms = parse_glossary(cfg_mgr.config.glossary).prompt_terms or None
        filename = file.filename or "audio"

        # Multi-provider compare mode
        if providers:
            names = [p.strip() for p in providers.split(",") if p.strip()]
            if not names:
                raise HTTPException(status_code=400, detail="providers parameter is empty.")
            try:
                results = await prov_reg.transcribe_many(pcm, names, local_only=local_only)
            except LocalOnlyError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            primary = next((r for r in results if r.get("ok") and r.get("text")), None)
            primary_text = primary["text"] if primary else ""
            refined_text = None
            llm_meta = None
            if llm_mode and llm_mode != "none" and primary_text:
                try:
                    ref = await call_refiner(
                        llm_refiner,
                        primary_text,
                        mode=llm_mode,
                        custom_prompt=llm_prompt,
                        glossary_terms=glossary_terms,
                    )
                    refined_text = ref.text
                    llm_meta = {"mode": ref.mode, "model": ref.model, "latency_ms": ref.latency_ms}
                except Exception as exc:
                    llm_meta = {"mode": llm_mode, "error": str(exc)}

            saved = hist_store.create_job(
                filename=filename,
                file_sha256=file_sha256,
                file_size=file_size,
                duration_seconds=round(duration_s, 3),
                provider=",".join(names),
                mode="compare",
                status="done",
                chunks_total=len(names),
                chunks_done=len(names),
                text=refined_text if refined_text is not None else primary_text,
                raw_text=primary_text,
                refined_text=refined_text or "",
                llm_mode=llm_mode or "none",
                llm_model=(llm_meta or {}).get("model", "") if isinstance(llm_meta, dict) else "",
                segments=list(primary.get("segments") or []) if primary else [],
                results=results,
            )
            return {
                "job_id": saved["id"],
                "mode": "compare",
                "duration_seconds": round(duration_s, 3),
                "results": results,
                "text": refined_text if refined_text is not None else primary_text,
                "raw_text": primary_text,
                "refined_text": refined_text,
                "llm": llm_meta,
            }

        # Single / auto-fallback mode (with optional online diarization)
        selected = provider or cfg_mgr.config.default_provider or "auto"
        diarized_segments: list[dict[str, Any]] | None = None
        if diarize:
            try:
                raw_text, actual_provider, latency_ms, diarized_segments, attempts = (
                    await _transcribe_with_online_diarization(
                        pcm,
                        duration_s,
                        provider_name=selected,
                        local_only=local_only,
                        session_id=session_id,
                        track=track,
                        num_speakers=num_speakers,
                        max_speakers=max_speakers,
                    )
                )
            except LocalOnlyError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            res = ASRResult(
                text=raw_text,
                provider=actual_provider,
                latency_ms=latency_ms,
                extra={"segments": diarized_segments, "chunks": len(diarized_segments)},
            )
        else:
            try:
                res, attempts = await prov_reg.transcribe_single(
                    pcm,
                    provider_name=selected,
                    local_only=local_only,
                )
            except LocalOnlyError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

        refined_text = None
        llm_meta = None
        if llm_mode and llm_mode != "none" and res.text:
            try:
                ref = await call_refiner(
                    llm_refiner,
                    res.text,
                    mode=llm_mode,
                    custom_prompt=llm_prompt,
                    glossary_terms=glossary_terms,
                )
                refined_text = ref.text
                llm_meta = {"mode": ref.mode, "model": ref.model, "latency_ms": ref.latency_ms}
            except Exception as exc:
                llm_meta = {"mode": llm_mode, "error": str(exc)}

        segments = list(res.extra.get("segments") or [])
        chunks_count = int(res.extra.get("chunks") or 1)
        speakers_summary = summarize_speakers(segments) if diarize else []
        saved = hist_store.create_job(
            filename=filename,
            file_sha256=file_sha256,
            file_size=file_size,
            duration_seconds=round(duration_s, 3),
            provider=res.provider,
            mode="diarize" if diarize else "single",
            status="done",
            chunks_total=chunks_count,
            chunks_done=chunks_count,
            text=refined_text if refined_text is not None else res.text,
            raw_text=res.text,
            refined_text=refined_text or "",
            llm_mode=llm_mode or "none",
            llm_model=(llm_meta or {}).get("model", "") if isinstance(llm_meta, dict) else "",
            segments=segments,
            speakers=speakers_summary,
            diarize=diarize,
            local_only=local_only,
        )

        payload: dict[str, Any] = {
            "job_id": saved["id"],
            "mode": "diarize" if diarize else "single",
            "provider": res.provider,
            "duration_seconds": round(duration_s, 3),
            "latency_ms": res.latency_ms,
            "text": refined_text if refined_text is not None else res.text,
            "raw_text": res.text,
            "refined_text": refined_text,
            "fallback_attempts": attempts,
            "llm": llm_meta,
        }
        if diarize:
            payload["diarized"] = True
            payload["speaker_id"] = segments[0]["speaker_id"] if segments else None
            payload["segments"] = segments
            payload["speakers"] = speakers_summary
        elif res.extra.get("chunks"):
            payload["chunks"] = res.extra["chunks"]
            payload["segments"] = segments
        return payload

    @app.post("/v1/audio/transcriptions", dependencies=[Depends(_require_asr)])
    async def openai_transcriptions(
        file: UploadFile = File(...),
        model: str = Form("auto"),
        language: str | None = Form(None),
        prompt: str | None = Form(None),
        response_format: str = Form("json"),
        llm_mode: str = Form("none"),
        llm_prompt: str | None = Form(None),
        diarize: bool = Form(False),
        session_id: str | None = Form(None),
        track: str = Form("default"),
        local_only: bool = Form(False),
        num_speakers: int | None = Form(None),
        max_speakers: int | None = Form(None),
    ) -> Any:
        pcm, duration_s, _sha, _size = await _read_and_normalize(file)
        glossary_terms = parse_glossary(cfg_mgr.config.glossary).prompt_terms or None

        # Map OpenAI model names like whisper-1 -> auto if not a known provider name
        known = {p["name"] for p in prov_reg.list_info()}
        selected = model if model in known or model == "auto" else "auto"

        if diarize:
            try:
                raw_text, actual_provider, latency_ms, diar_segments, _ = (
                    await _transcribe_with_online_diarization(
                        pcm,
                        duration_s,
                        provider_name=selected,
                        local_only=local_only,
                        session_id=session_id,
                        track=track,
                        num_speakers=num_speakers,
                        max_speakers=max_speakers,
                    )
                )
            except LocalOnlyError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            res = ASRResult(
                text=raw_text,
                provider=actual_provider,
                latency_ms=latency_ms,
                extra={"segments": diar_segments, "chunks": len(diar_segments)},
            )
        else:
            try:
                res, _ = await prov_reg.transcribe_single(
                    pcm,
                    provider_name=selected,
                    local_only=local_only,
                )
            except LocalOnlyError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc

        final_text = res.text
        refined_text = None
        if llm_mode and llm_mode != "none" and res.text:
            try:
                ref = await call_refiner(
                    llm_refiner,
                    res.text,
                    mode=llm_mode,
                    custom_prompt=llm_prompt or prompt,
                    glossary_terms=glossary_terms,
                )
                refined_text = ref.text
                final_text = ref.text
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"LLM refinement failed: {exc}") from exc

        fmt = (response_format or "json").lower()
        if fmt == "text":
            return PlainTextResponse(final_text)
        if fmt == "verbose_json":
            raw_segs = res.extra.get("segments") or [
                {
                    "index": 0,
                    "start_s": 0.0,
                    "end_s": round(duration_s, 3),
                    "text": final_text,
                }
            ]
            openai_segments = []
            for idx, s in enumerate(raw_segs):
                start_val = round(float(s.get("start_s", s.get("start", 0.0))), 3)
                end_val = round(float(s.get("end_s", s.get("end", duration_s))), 3)
                seg_item: dict[str, Any] = {
                    "id": int(s.get("id", s.get("index", idx))),
                    "seek": 0,
                    "start": start_val,
                    "end": end_val,
                    "text": str(s.get("text", "")),
                    "tokens": [],
                    "temperature": 0.0,
                    "avg_logprob": 0.0,
                    "compression_ratio": 1.0,
                    "no_speech_prob": 0.0,
                }
                if diarize:
                    seg_item.update(
                        {
                            "index": int(s.get("index", idx)),
                            "start_s": start_val,
                            "end_s": end_val,
                            "start_ms": int(s.get("start_ms", round(start_val * 1000))),
                            "end_ms": int(s.get("end_ms", round(end_val * 1000))),
                            "speaker_id": s.get("speaker_id"),
                            "speaker_name": s.get("speaker_name"),
                            "speaker_confidence": s.get("speaker_confidence", "high"),
                            "provider": s.get("provider", res.provider),
                        }
                    )
                openai_segments.append(seg_item)
            verbose_payload: dict[str, Any] = {
                "task": "transcribe",
                "language": language or "zh",
                "duration": round(duration_s, 3),
                "text": final_text,
                "segments": openai_segments,
                "provider": res.provider,
                "latency_ms": res.latency_ms,
                "raw_text": res.text,
                "refined_text": refined_text,
            }
            if diarize:
                verbose_payload["diarized"] = True
                verbose_payload["speaker_id"] = (
                    openai_segments[0].get("speaker_id") if openai_segments else None
                )
            if res.extra.get("chunks"):
                verbose_payload["chunks"] = res.extra.get("chunks", len(openai_segments))
            return JSONResponse(verbose_payload)
        return JSONResponse({"text": final_text})

    # ── Full-Duplex Streaming WebSocket ─────────────────────────────────

    @app.websocket("/ws/transcribe")
    async def ws_transcribe(
        websocket: WebSocket,
        provider: str = "auto",
        llm_mode: str = "none",
        llm_prompt: str | None = None,
        sample_rate: int = 16000,
    ) -> None:
        await websocket.accept()

        if not cfg_mgr.config.enable_asr:
            await websocket.send_json(
                {"type": "error", "code": "asr_disabled", "detail": "ASR module is disabled."}
            )
            await websocket.close(code=1008)
            return

        if sample_rate != 16000:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "invalid_sample_rate",
                    "detail": f"WS /ws/transcribe requires sample_rate=16000 (got {sample_rate}).",
                }
            )
            await websocket.close(code=1008)
            return

        selected_provider = (provider or "").strip() or "auto"
        try:
            candidates = prov_reg.resolve_streaming_candidates(selected_provider)
        except KeyError as exc:
            await websocket.send_json(
                {"type": "error", "code": "unknown_provider", "detail": str(exc)}
            )
            await websocket.close(code=1008)
            return
        except ValueError as exc:
            await websocket.send_json(
                {"type": "error", "code": "unsupported_provider", "detail": str(exc)}
            )
            await websocket.close(code=1008)
            return
        except RuntimeError as exc:
            await websocket.send_json(
                {"type": "error", "code": "provider_unavailable", "detail": str(exc)}
            )
            await websocket.close(code=1008)
            return

        active_provider = candidates[0]
        max_pcm_bytes = min(cfg_mgr.config.max_upload_mb * 1024 * 1024, 32 * 1024 * 1024)
        pcm_history = bytearray()
        total_pcm_bytes = 0

        audio_queue: queue.Queue[bytes | None] = queue.Queue()
        cancel_event = threading.Event()
        partial_queue: asyncio.Queue[str | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        send_lock = asyncio.Lock()
        last_sent_partial = ""

        finish_event = asyncio.Event()
        abort_event = asyncio.Event()

        partial_task: asyncio.Task[None] | None = None
        provider_task: asyncio.Task[ASRResult] | None = None
        receiver_task: asyncio.Task[None] | None = None
        active_async_task: asyncio.Task[Any] | None = None

        cancelled = False
        disconnected = False
        too_large = False
        finished = False
        stream_dropped_audio = False
        ws_closed = False

        def on_partial(text: str) -> None:
            if cancel_event.is_set():
                return
            try:
                loop.call_soon_threadsafe(partial_queue.put_nowait, text)
            except RuntimeError:
                pass

        async def send_json(payload: dict[str, Any]) -> bool:
            if disconnected or ws_closed:
                return False
            async with send_lock:
                if disconnected or ws_closed:
                    return False
                try:
                    await websocket.send_json(payload)
                    return True
                except Exception:
                    return False

        async def close_ws(code: int = 1000) -> None:
            nonlocal ws_closed
            if disconnected or ws_closed:
                return
            async with send_lock:
                if disconnected or ws_closed:
                    return
                ws_closed = True
                try:
                    await websocket.close(code=code)
                except Exception:
                    pass

        def _trigger_abort(*, is_disconnect: bool = False, is_too_large: bool = False) -> None:
            nonlocal cancelled, disconnected, too_large
            cancelled = True
            if is_disconnect:
                disconnected = True
            if is_too_large:
                too_large = True
            cancel_event.set()
            audio_queue.put(None)
            abort_event.set()
            finish_event.set()
            if active_async_task is not None and not active_async_task.done():
                active_async_task.cancel()

        async def partial_sender() -> None:
            nonlocal last_sent_partial
            while True:
                item = await partial_queue.get()
                if item is None:
                    return
                if cancel_event.is_set() or cancelled:
                    continue
                cleaned = item.strip()
                if cfg_mgr.config.glossary and cleaned:
                    cleaned = apply_glossary_replacements(cleaned, cfg_mgr.config.glossary)
                if not cleaned or cleaned == last_sent_partial:
                    continue
                last_sent_partial = cleaned
                ok = await send_json(
                    {
                        "type": "partial",
                        "text": cleaned,
                        "provider": active_provider.name,
                    }
                )
                if not ok:
                    return

        async def receiver_loop() -> None:
            nonlocal total_pcm_bytes, finished, stream_dropped_audio
            while True:
                try:
                    msg = await websocket.receive()
                except (WebSocketDisconnect, RuntimeError):
                    _trigger_abort(is_disconnect=True)
                    return

                if msg.get("type") == "websocket.disconnect":
                    _trigger_abort(is_disconnect=True)
                    return

                raw_bytes = msg.get("bytes")
                if raw_bytes is not None:
                    if finished or cancelled:
                        continue
                    if raw_bytes:
                        if total_pcm_bytes + len(raw_bytes) > max_pcm_bytes:
                            _trigger_abort(is_too_large=True)
                            return
                        total_pcm_bytes += len(raw_bytes)
                        pcm_history.extend(raw_bytes)
                        if provider_task is not None and provider_task.done():
                            stream_dropped_audio = True
                        else:
                            audio_queue.put(raw_bytes)
                    continue

                raw_text_msg = msg.get("text")
                if raw_text_msg is not None:
                    try:
                        ctrl = json.loads(raw_text_msg)
                    except ValueError:
                        continue
                    if not isinstance(ctrl, dict):
                        continue
                    msg_type = ctrl.get("type")
                    if msg_type == "cancel":
                        _trigger_abort()
                        return
                    if msg_type == "finish" and not finished and not cancelled:
                        finished = True
                        audio_queue.put(None)
                        finish_event.set()
                        continue

        async def _stop_background(wait_provider: bool = True) -> None:
            cancel_event.set()
            audio_queue.put(None)
            partial_queue.put_nowait(None)
            if partial_task is not None and not partial_task.done():
                partial_task.cancel()
                try:
                    await partial_task
                except (asyncio.CancelledError, Exception):
                    pass
            if receiver_task is not None and not receiver_task.done():
                receiver_task.cancel()
                try:
                    await receiver_task
                except (asyncio.CancelledError, Exception):
                    pass
            if wait_provider and provider_task is not None and not provider_task.done():
                try:
                    await asyncio.wait_for(provider_task, timeout=3.0)
                except Exception:
                    pass

        try:
            partial_task = asyncio.create_task(partial_sender())
            provider_task = asyncio.create_task(
                asyncio.to_thread(
                    active_provider.stream_transcribe,
                    audio_queue,
                    on_partial,
                    sample_rate,
                    cfg_mgr.config.provider_timeout_seconds,
                    cancel_event,
                )
            )
            await send_json(
                {
                    "type": "ready",
                    "provider": active_provider.name,
                    "sample_rate": sample_rate,
                }
            )
            receiver_task = asyncio.create_task(receiver_loop())

            await finish_event.wait()

            if too_large:
                await _stop_background(wait_provider=True)
                await send_json(
                    {
                        "type": "error",
                        "code": "audio_too_large",
                        "detail": f"Streaming audio exceeds max session limit ({max_pcm_bytes} bytes).",
                    }
                )
                await close_ws(1009)
                return

            if cancelled or not finished:
                await _stop_background(wait_provider=True)
                await close_ws(1000)
                return

            abort_waiter = asyncio.create_task(abort_event.wait())
            try:
                await asyncio.wait(
                    {provider_task, abort_waiter},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not abort_waiter.done():
                    abort_waiter.cancel()
                    try:
                        await abort_waiter
                    except asyncio.CancelledError:
                        pass

            if cancelled or abort_event.is_set():
                await _stop_background(wait_provider=True)
                await close_ws(1000)
                return

            stream_result: ASRResult | None = None
            stream_error: Exception | None = None
            try:
                stream_result = await provider_task
            except Exception as exc:
                stream_error = exc

            if stream_dropped_audio:
                stream_result = None
                stream_error = RuntimeError("Streaming provider exited before end of audio")

            partial_queue.put_nowait(None)
            await partial_task

            if cancelled or abort_event.is_set():
                await _stop_background(wait_provider=False)
                await close_ws(1000)
                return

            final_result: ASRResult | None = stream_result
            final_error: Exception | None = stream_error
            used_fallback = False
            stream_succeeded_empty = stream_error is None and (
                stream_result is None or not stream_result.text.strip()
            )
            if (
                not cancelled
                and len(pcm_history) >= 3200
                and (stream_error is not None or stream_succeeded_empty)
            ):
                active_async_task = asyncio.create_task(
                    prov_reg.transcribe_single(
                        bytes(pcm_history),
                        provider_name=selected_provider,
                        sample_rate=sample_rate,
                    )
                )
                try:
                    fb_res, _ = await active_async_task
                    final_result = fb_res
                    final_error = None
                    used_fallback = True
                except asyncio.CancelledError:
                    if cancelled or abort_event.is_set():
                        await _stop_background(wait_provider=False)
                        await close_ws(1000)
                        return
                    raise
                except Exception as fb_exc:
                    if stream_succeeded_empty and _is_all_empty_fallback_error(fb_exc):
                        final_result = stream_result or ASRResult(
                            text="",
                            provider=active_provider.name,
                            latency_ms=0,
                        )
                        final_error = None
                    else:
                        final_error = fb_exc
                        final_result = None
                finally:
                    active_async_task = None

            if cancelled or abort_event.is_set():
                await _stop_background(wait_provider=False)
                await close_ws(1000)
                return

            if final_error is not None and final_result is None:
                await _stop_background(wait_provider=False)
                await send_json(
                    {
                        "type": "error",
                        "code": "transcription_failed",
                        "detail": str(final_error),
                    }
                )
                await close_ws(1011)
                return

            raw_text = (final_result.text if final_result is not None else "").strip()
            if cfg_mgr.config.glossary and raw_text and not used_fallback:
                raw_text = apply_glossary_replacements(raw_text, cfg_mgr.config.glossary)
            final_provider = (
                (final_result.provider if final_result is not None else "")
                or active_provider.name
            )
            latency_ms = int(final_result.latency_ms) if final_result is not None else 0
            duration_s = round(total_pcm_bytes / (sample_rate * 2), 3) if sample_rate else 0.0

            refined_text: str | None = None
            llm_meta: dict[str, Any] | None = None
            if llm_mode and llm_mode != "none" and raw_text:
                if cancelled or abort_event.is_set():
                    await _stop_background(wait_provider=False)
                    await close_ws(1000)
                    return
                await send_json(
                    {
                        "type": "status",
                        "stage": "polishing",
                        "provider": final_provider,
                        "raw_text": raw_text,
                    }
                )
                glossary_terms = parse_glossary(cfg_mgr.config.glossary).prompt_terms or None
                active_async_task = asyncio.create_task(
                    call_refiner(
                        llm_refiner,
                        raw_text,
                        mode=llm_mode,
                        custom_prompt=llm_prompt,
                        glossary_terms=glossary_terms,
                    )
                )
                try:
                    ref = await active_async_task
                    refined_text = ref.text
                    llm_meta = {
                        "mode": ref.mode,
                        "model": ref.model,
                        "latency_ms": ref.latency_ms,
                    }
                except asyncio.CancelledError:
                    if cancelled or abort_event.is_set():
                        await _stop_background(wait_provider=False)
                        await close_ws(1000)
                        return
                    raise
                except Exception as exc:
                    llm_meta = {"mode": llm_mode, "error": str(exc)}
                finally:
                    active_async_task = None

            if cancelled or abort_event.is_set():
                await _stop_background(wait_provider=False)
                await close_ws(1000)
                return

            final_text = refined_text if refined_text is not None else raw_text
            pcm_sha256 = hashlib.sha256(pcm_history).hexdigest() if pcm_history else ""
            saved = hist_store.create_job(
                filename="stream.pcm",
                file_sha256=pcm_sha256,
                file_size=total_pcm_bytes,
                duration_seconds=duration_s,
                provider=final_provider,
                mode="stream",
                status="done",
                chunks_total=1,
                chunks_done=1,
                text=final_text,
                raw_text=raw_text,
                refined_text=refined_text or "",
                llm_mode=llm_mode or "none",
                llm_model=(llm_meta or {}).get("model", "") if isinstance(llm_meta, dict) else "",
            )

            if receiver_task is not None and not receiver_task.done():
                receiver_task.cancel()
                try:
                    await receiver_task
                except (asyncio.CancelledError, Exception):
                    pass

            await send_json(
                {
                    "type": "final",
                    "job_id": saved["id"],
                    "provider": final_provider,
                    "duration_seconds": duration_s,
                    "latency_ms": latency_ms,
                    "text": final_text,
                    "raw_text": raw_text,
                    "refined_text": refined_text,
                    "llm": llm_meta,
                }
            )
            await close_ws(1000)
        except WebSocketDisconnect:
            _trigger_abort(is_disconnect=True)
        finally:
            cancel_event.set()
            audio_queue.put(None)
            partial_queue.put_nowait(None)
            for task in (active_async_task, receiver_task, partial_task):
                if task is not None:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except (asyncio.CancelledError, Exception):
                            pass
                    elif not task.cancelled():
                        task.exception()
            if provider_task is not None:
                if not provider_task.done():
                    try:
                        await asyncio.wait_for(provider_task, timeout=3.0)
                    except Exception:
                        pass
                elif not provider_task.cancelled():
                    provider_task.exception()

    # ── Async Jobs & SSE ────────────────────────────────────────────────

    @app.post("/api/jobs", dependencies=[Depends(_require_asr)])
    async def submit_job(
        file: UploadFile = File(...),
        provider: str = Form("auto"),
        providers: str | None = Form(None),
        llm_mode: str = Form("none"),
        llm_prompt: str | None = Form(None),
        force: bool = Form(False),
        diarize: bool = Form(False),
        session_id: str | None = Form(None),
        track: str = Form("default"),
        local_only: bool = Form(False),
        num_speakers: int | None = Form(None),
        min_speakers: int | None = Form(None),
        max_speakers: int | None = Form(None),
    ) -> JSONResponse:
        raw = await _read_upload_bytes(file)
        result = jobs_mgr.submit_job(
            raw_bytes=raw,
            filename=file.filename or "audio",
            provider=provider,
            providers=providers,
            llm_mode=llm_mode,
            llm_prompt=llm_prompt,
            force=force,
            diarize=diarize,
            session_id=session_id,
            track=track,
            local_only=local_only,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        status_code = 200 if result.get("cached") else 202
        return JSONResponse(content=result, status_code=status_code)

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        job = hist_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        job = hist_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

        async def event_stream():
            if job["status"] == "done":
                yield _sse_frame("done", job)
                return
            if job["status"] == "failed":
                yield _sse_frame("error", {"job_id": job_id, "status": "failed", "error": job.get("error", "")})
                return

            q = jobs_mgr.subscribe(job_id)
            try:
                # Re-check after subscribing to avoid missing terminal event
                latest = hist_store.get_job(job_id)
                if latest is None:
                    return
                if latest["status"] == "done":
                    yield _sse_frame("done", latest)
                    return
                if latest["status"] == "failed":
                    yield _sse_frame(
                        "error",
                        {"job_id": job_id, "status": "failed", "error": latest.get("error", "")},
                    )
                    return

                yield _sse_frame(
                    "status",
                    {
                        "job_id": job_id,
                        "status": latest["status"],
                        "chunks_done": latest["chunks_done"],
                        "chunks_total": latest["chunks_total"],
                    },
                )

                while True:
                    try:
                        item = await asyncio.wait_for(q.get(), timeout=15.0)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if item is None:
                        break
                    yield _sse_frame(item["event"], item["data"])
                    if item["event"] in ("done", "error"):
                        break
            finally:
                jobs_mgr.unsubscribe(job_id, q)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ── History, Re-Refine & Export ─────────────────────────────────────

    @app.get("/api/history")
    async def list_history(
        q: str | None = Query(None),
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
    ) -> dict[str, Any]:
        items = hist_store.list_jobs(q=q, limit=limit, offset=offset)
        return {"items": items, "count": len(items)}

    @app.get("/api/history/{job_id}")
    async def get_history_item(job_id: str) -> dict[str, Any]:
        job = hist_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return job

    @app.delete("/api/history/{job_id}")
    async def delete_history_item(job_id: str) -> dict[str, Any]:
        deleted = hist_store.delete_job(job_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return {"deleted": True, "id": job_id}

    @app.post("/api/history/{job_id}/refine")
    async def refine_history_item(job_id: str, body: RefineRequest) -> dict[str, Any]:
        try:
            return await jobs_mgr.refine_existing_job(
                job_id=job_id,
                llm_mode=body.llm_mode,
                llm_prompt=body.llm_prompt,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"LLM refinement failed: {exc}") from exc

    @app.get("/api/history/{job_id}/export")
    async def export_history_item(
        job_id: str,
        format: str = Query("txt"),
    ) -> Response:
        job = hist_store.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        fmt = (format or "txt").strip().lower()
        if fmt not in EXPORT_MIME_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported export format '{fmt}'. Valid: {', '.join(EXPORT_MIME_TYPES)}",
            )
        content = export_transcript(job, fmt)
        stem = Path(job.get("filename") or f"transcript-{job_id[:8]}").stem or f"transcript-{job_id[:8]}"
        dl_name = f"{stem}.{fmt}"
        ascii_fallback = f"transcript-{job_id[:8]}.{fmt}"
        disposition = f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(dl_name)}"
        return Response(
            content=content.encode("utf-8"),
            media_type=EXPORT_MIME_TYPES[fmt],
            headers={"Content-Disposition": disposition},
        )

    # ── Text-to-Speech (TTS) Module ─────────────────────────────────────

    if cfg_mgr.config.enable_tts:

        @app.get("/api/tts/providers")
        async def list_tts_providers() -> dict[str, Any]:
            return {
                "default_provider": cfg_mgr.config.tts.default_provider,
                "default_voice": cfg_mgr.config.tts.default_voice,
                "enabled_providers": cfg_mgr.config.tts.enabled_providers,
                "max_text_chars": cfg_mgr.config.tts.max_text_chars,
                "providers": tts_reg.list_info(),
            }

        @app.get("/api/tts/voices")
        async def list_tts_voices(
            provider: str | None = Query(None),
            lang: str | None = Query(None),
            all: bool = Query(False),
        ) -> dict[str, Any]:
            try:
                voices = await tts_reg.list_voices(provider=provider, lang=lang, include_all=all)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {
                "voices": [v.to_dict() for v in voices],
                "count": len(voices),
            }

        @app.post("/api/tts/synthesize")
        async def api_tts_synthesize(body: TTSSynthesizeRequest) -> Response:
            try:
                res, attempts = await tts_reg.synthesize(
                    text=body.text,
                    provider=body.provider,
                    voice=body.voice,
                    speed=body.speed,
                    response_format=body.response_format,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"TTS synthesis failed: {exc}") from exc

            if body.return_base64:
                return JSONResponse(
                    {
                        "provider": res.provider,
                        "voice": res.voice,
                        "format": res.format,
                        "media_type": res.media_type,
                        "latency_ms": res.latency_ms,
                        "size_bytes": len(res.audio_bytes),
                        "audio_base64": base64.b64encode(res.audio_bytes).decode("ascii"),
                        "fallback_attempts": attempts,
                    }
                )
            return Response(
                content=res.audio_bytes,
                media_type=res.media_type,
                headers={
                    "X-TTS-Provider": res.provider,
                    "X-TTS-Voice": res.voice,
                    "X-TTS-Latency-Ms": str(res.latency_ms),
                },
            )

        @app.post("/v1/audio/speech")
        async def openai_audio_speech(body: OpenAISpeechRequest) -> Response:
            provider_name = tts_reg.resolve_provider_from_model(body.model)
            try:
                res, _ = await tts_reg.synthesize(
                    text=body.input,
                    provider=provider_name,
                    voice=body.voice,
                    speed=body.speed,
                    response_format=body.response_format,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"TTS synthesis failed: {exc}") from exc

            return Response(
                content=res.audio_bytes,
                media_type=res.media_type,
                headers={
                    "X-TTS-Provider": res.provider,
                    "X-TTS-Voice": res.voice,
                    "X-TTS-Latency-Ms": str(res.latency_ms),
                },
            )

    if cfg_mgr.config.enable_ui:
        index_file = STATIC_DIR / "index.html"

        @app.get("/", include_in_schema=False)
        async def serve_ui() -> FileResponse:
            return FileResponse(index_file, media_type="text/html; charset=utf-8")

    return app
