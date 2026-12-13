"""Background async job manager with SQLite persistence and SSE event fan-out."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from asr_hub.audio import load_pcm_from_file
from asr_hub.config import ConfigManager
from asr_hub.diarization.base import BaseDiarizer, BaseSpeakerEmbedder, DiarizationOptions
from asr_hub.diarization.pipeline import OfflineDiarizationPipeline
from asr_hub.diarization.session_store import SpeakerSessionStore
from asr_hub.glossary import parse_glossary
from asr_hub.history import HistoryStore
from asr_hub.llm.refiner import LLMRefiner, RefineResult
from asr_hub.providers.registry import ProviderRegistry


async def call_refiner(
    refiner: LLMRefiner,
    text: str,
    *,
    mode: str,
    custom_prompt: str | None = None,
    glossary_terms: list[str] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> RefineResult:
    """Invoke `refiner.refine` while staying compatible with minimal test doubles."""
    sig = inspect.signature(refiner.refine)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {"mode": mode, "custom_prompt": custom_prompt}
    if has_var_kw or "glossary_terms" in params:
        kwargs["glossary_terms"] = glossary_terms
    if has_var_kw or "on_progress" in params:
        kwargs["on_progress"] = on_progress
    return await refiner.refine(text, **kwargs)


class JobManager:
    """Manages async transcription jobs, persists to HistoryStore, and broadcasts SSE events."""

    def __init__(
        self,
        config_manager: ConfigManager,
        registry: ProviderRegistry,
        refiner: LLMRefiner,
        history: HistoryStore,
        *,
        diarizer: BaseDiarizer | None = None,
        embedder: BaseSpeakerEmbedder | None = None,
        session_store: SpeakerSessionStore | None = None,
    ) -> None:
        self.config_manager = config_manager
        self.registry = registry
        self.refiner = refiner
        self.history = history
        self.diarizer = diarizer
        self.embedder = embedder
        self.session_store = session_store
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any] | None]]] = {}

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any] | None]:
        q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue[dict[str, Any] | None]) -> None:
        subs = self._subscribers.get(job_id)
        if not subs:
            return
        try:
            subs.remove(q)
        except ValueError:
            pass
        if not subs:
            self._subscribers.pop(job_id, None)

    def _publish(self, job_id: str, event: str, data: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            q.put_nowait({"event": event, "data": data})

    def _close_subscribers(self, job_id: str) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            q.put_nowait(None)

    def submit_job(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        provider: str = "auto",
        providers: str | None = None,
        llm_mode: str = "none",
        llm_prompt: str | None = None,
        force: bool = False,
        diarize: bool = False,
        session_id: str | None = None,
        track: str = "default",
        local_only: bool = False,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> dict[str, Any]:
        file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        file_size = len(raw_bytes)
        if providers and providers.strip():
            mode = "compare"
        elif diarize:
            mode = "diarize"
        else:
            mode = "single"
        selected_provider = (
            providers.strip()
            if mode == "compare" and providers
            else (provider or self.config_manager.config.default_provider or "auto")
        )

        if not force and mode in ("single", "diarize"):
            existing = self.history.find_latest_by_sha256(
                file_sha256,
                provider=selected_provider if selected_provider != "auto" else None,
                mode=mode,
                diarize=diarize,
                local_only=local_only,
            )
            if existing is not None:
                return {
                    "job_id": existing["id"],
                    "status": existing["status"],
                    "filename": existing["filename"],
                    "file_sha256": existing["file_sha256"],
                    "cached": True,
                    "job": existing,
                }

        suffix = Path(filename or "audio.bin").suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, prefix="asr_hub_", suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            temp_path = Path(tmp.name)

        job = self.history.create_job(
            filename=filename or "audio",
            file_sha256=file_sha256,
            file_size=file_size,
            provider=selected_provider,
            mode=mode,
            status="queued",
            llm_mode=llm_mode or "none",
            diarize=diarize,
            local_only=local_only,
        )
        job_id = job["id"]

        task = asyncio.create_task(
            self._run_job(
                job_id=job_id,
                temp_path=temp_path,
                provider=selected_provider,
                providers=providers,
                mode=mode,
                llm_mode=llm_mode or "none",
                llm_prompt=llm_prompt,
                diarize=diarize,
                session_id=session_id,
                track=track or "default",
                local_only=local_only,
                num_speakers=num_speakers,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )
        )
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t, jid=job_id: self._tasks.pop(jid, None))

        return {
            "job_id": job_id,
            "status": "queued",
            "filename": job["filename"],
            "file_sha256": file_sha256,
            "cached": False,
        }

    async def _run_job(
        self,
        *,
        job_id: str,
        temp_path: Path,
        provider: str,
        providers: str | None,
        mode: str,
        llm_mode: str,
        llm_prompt: str | None,
        diarize: bool = False,
        session_id: str | None = None,
        track: str = "default",
        local_only: bool = False,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> None:
        try:
            self.history.update_job(job_id, status="running")
            self._publish(job_id, "status", {"job_id": job_id, "status": "running", "stage": "decoding"})

            normalized = await asyncio.to_thread(load_pcm_from_file, temp_path)
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

            duration_s = round(normalized.duration_seconds, 3)
            self.history.update_job(job_id, duration_seconds=duration_s)

            raw_text = ""
            actual_provider = provider
            segments: list[dict[str, Any]] = []
            results: list[dict[str, Any]] = []
            speakers: list[dict[str, Any]] = []
            chunks_total = 1
            chunks_done = 0

            if mode == "compare":
                names = [p.strip() for p in (providers or "").split(",") if p.strip()]
                if not names:
                    raise ValueError("providers parameter is empty.")
                self._publish(
                    job_id,
                    "progress",
                    {"job_id": job_id, "stage": "asr", "done": 0, "total": len(names), "percent": 0},
                )
                results = await self.registry.transcribe_many(
                    normalized.pcm,
                    names,
                    local_only=local_only,
                )
                primary = next((r for r in results if r.get("ok") and r.get("text")), None)
                raw_text = str(primary["text"]) if primary else ""
                actual_provider = ",".join(names)
                if primary and primary.get("segments"):
                    segments = list(primary["segments"])
                chunks_total = len(names)
                chunks_done = len(names)
                self._publish(
                    job_id,
                    "progress",
                    {"job_id": job_id, "stage": "asr", "done": chunks_done, "total": chunks_total, "percent": 100},
                )
            elif diarize:
                diar_cfg = self.config_manager.config.diarization
                if not diar_cfg.enabled:
                    raise RuntimeError(
                        "Speaker diarization is disabled (set ASR_HUB_DIARIZATION__ENABLED=true)."
                    )
                if self.diarizer is None:
                    raise RuntimeError("Speaker diarization engine is not configured.")
                diar_ok, diar_reason = self.diarizer.is_available()
                if not diar_ok:
                    raise RuntimeError(diar_reason or "Speaker diarization engine is unavailable.")

                def on_stage(stage: str, percent: int) -> None:
                    self._publish(
                        job_id,
                        "progress",
                        {"job_id": job_id, "stage": stage, "percent": percent},
                    )

                def on_diar_asr_progress(done: int, total: int, seg: dict[str, Any]) -> None:
                    nonlocal chunks_done, chunks_total
                    chunks_done = done
                    chunks_total = total
                    self.history.update_job(job_id, chunks_done=done, chunks_total=total)
                    pct = int(round((done / total) * 100)) if total else 100
                    self._publish(
                        job_id,
                        "progress",
                        {
                            "job_id": job_id,
                            "stage": "asr",
                            "done": done,
                            "total": total,
                            "percent": pct,
                            "provider": seg.get("provider", ""),
                            "speaker_id": seg.get("speaker_id", ""),
                        },
                    )

                pipeline = OfflineDiarizationPipeline(
                    config=diar_cfg,
                    diarizer=self.diarizer,
                    embedder=self.embedder,
                    registry=self.registry,
                    session_store=self.session_store,
                )
                diar_res = await pipeline.run(
                    normalized.pcm,
                    sample_rate=normalized.sample_rate,
                    provider_name=provider,
                    local_only=local_only,
                    session_id=session_id,
                    track=track,
                    options=DiarizationOptions(
                        num_speakers=num_speakers,
                        min_speakers=min_speakers,
                        max_speakers=max_speakers,
                    ),
                    on_stage=on_stage,
                    on_asr_progress=on_diar_asr_progress,
                )
                raw_text = diar_res.text
                actual_provider = diar_res.provider
                segments = diar_res.segments
                speakers = diar_res.speakers
                chunks_total = diar_res.chunks_total
                chunks_done = chunks_total
                self._publish(
                    job_id,
                    "progress",
                    {
                        "job_id": job_id,
                        "stage": "asr",
                        "done": chunks_done,
                        "total": chunks_total,
                        "percent": 100,
                        "provider": actual_provider,
                    },
                )
            else:
                def on_asr_progress(done: int, total: int, seg: dict[str, Any]) -> None:
                    nonlocal chunks_done, chunks_total
                    chunks_done = done
                    chunks_total = total
                    self.history.update_job(job_id, chunks_done=done, chunks_total=total)
                    pct = int(round((done / total) * 100)) if total else 100
                    self._publish(
                        job_id,
                        "progress",
                        {
                            "job_id": job_id,
                            "stage": "asr",
                            "done": done,
                            "total": total,
                            "percent": pct,
                            "provider": seg.get("provider", ""),
                        },
                    )

                res, _attempts = await self.registry.transcribe_single(
                    normalized.pcm,
                    provider_name=provider,
                    on_progress=on_asr_progress,
                    local_only=local_only,
                )
                raw_text = res.text
                actual_provider = res.provider
                segments = list(res.extra.get("segments") or [])
                chunks_total = int(res.extra.get("chunks") or 1)
                chunks_done = chunks_total
                self._publish(
                    job_id,
                    "progress",
                    {
                        "job_id": job_id,
                        "stage": "asr",
                        "done": chunks_done,
                        "total": chunks_total,
                        "percent": 100,
                        "provider": actual_provider,
                    },
                )

            refined_text = ""
            llm_model = ""
            soft_error = ""
            effective_llm_mode = llm_mode or "none"

            if effective_llm_mode != "none" and raw_text:
                self.history.update_job(job_id, status="refining")
                self._publish(job_id, "status", {"job_id": job_id, "status": "refining", "stage": "llm"})
                glossary_terms = parse_glossary(self.config_manager.config.glossary).prompt_terms

                def on_llm_progress(stage: str, done: int, total: int) -> None:
                    pct = int(round((done / total) * 100)) if total else 100
                    self._publish(
                        job_id,
                        "progress",
                        {
                            "job_id": job_id,
                            "stage": f"llm_{stage}",
                            "done": done,
                            "total": total,
                            "percent": pct,
                        },
                    )

                try:
                    ref = await call_refiner(
                        self.refiner,
                        raw_text,
                        mode=effective_llm_mode,
                        custom_prompt=llm_prompt,
                        glossary_terms=glossary_terms or None,
                        on_progress=on_llm_progress,
                    )
                    refined_text = ref.text
                    llm_model = ref.model
                except Exception as exc:
                    soft_error = f"LLM refine skipped: {exc}"

            final_text = refined_text or raw_text
            updated = self.history.update_job(
                job_id,
                status="done",
                provider=actual_provider,
                duration_seconds=duration_s,
                chunks_total=chunks_total,
                chunks_done=chunks_done,
                error=soft_error,
                text=final_text,
                raw_text=raw_text,
                refined_text=refined_text,
                llm_mode=effective_llm_mode,
                llm_model=llm_model,
                segments=segments,
                results=results,
                speakers=speakers,
            )
            self._publish(job_id, "done", updated or {"id": job_id, "status": "done"})
        except Exception as exc:
            err_msg = str(exc)
            self.history.update_job(job_id, status="failed", error=err_msg)
            self._publish(job_id, "error", {"job_id": job_id, "status": "failed", "error": err_msg})
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._close_subscribers(job_id)

    async def refine_existing_job(
        self,
        job_id: str,
        llm_mode: str,
        llm_prompt: str | None = None,
    ) -> dict[str, Any]:
        job = self.history.get_job(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")

        base_text = str(job.get("raw_text") or job.get("text") or "")
        if not base_text.strip():
            raise ValueError("Job has no transcript text to refine.")

        if llm_mode == "none":
            updated = self.history.update_job(
                job_id,
                refined_text="",
                text=base_text,
                llm_mode="none",
                llm_model="",
                error="",
            )
            assert updated is not None
            return updated

        glossary_terms = parse_glossary(self.config_manager.config.glossary).prompt_terms
        ref = await call_refiner(
            self.refiner,
            base_text,
            mode=llm_mode,
            custom_prompt=llm_prompt,
            glossary_terms=glossary_terms or None,
        )
        updated = self.history.update_job(
            job_id,
            refined_text=ref.text,
            text=ref.text,
            llm_mode=ref.mode,
            llm_model=ref.model,
            error="",
        )
        assert updated is not None
        return updated

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()
