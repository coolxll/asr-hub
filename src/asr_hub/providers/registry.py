"""Provider registry with priority-ordered auto-fallback and multi-provider compare."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from asr_hub.chunker import AudioChunk, split_pcm_on_silence
from asr_hub.config import AppConfig, normalize_openai_endpoint_slug
from asr_hub.glossary import (
    apply_glossary_replacements,
    apply_glossary_to_segments,
    build_whisper_initial_prompt,
    parse_glossary,
)
from asr_hub.providers._common import StateStore
from asr_hub.providers.baidu import BaiduProvider
from asr_hub.providers.base import ASRResult, BaseASRProvider
from asr_hub.providers.dashscope import DashScopeProvider
from asr_hub.providers.deepgram import DeepgramProvider
from asr_hub.providers.doubao import DoubaoProvider
from asr_hub.providers.ifly import IFlyProvider
from asr_hub.providers.local_funasr import LocalFunASRProvider
from asr_hub.providers.local_mlx import LocalMLXProvider
from asr_hub.providers.local_sensevoice import LocalSenseVoiceProvider
from asr_hub.providers.local_sherpa_streaming import LocalSherpaStreamingProvider
from asr_hub.providers.local_whisper import LocalWhisperProvider
from asr_hub.providers.openai_compat import OpenAICompatASRProvider
from asr_hub.providers.qwen import QwenProvider
from asr_hub.providers.volcengine import VolcengineASRProvider
from asr_hub.providers.wetype import WeTypeProvider


def _extra_openai_provider_name(raw_name: str) -> str:
    slug = normalize_openai_endpoint_slug(raw_name)
    if not slug:
        return ""
    return f"openai_compat:{slug}"


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return 0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF


def _join_chunk_texts(texts: list[str]) -> str:
    out = ""
    for raw in texts:
        part = raw.strip()
        if not part:
            continue
        if out and not _is_cjk(out[-1]) and not _is_cjk(part[0]):
            out += " "
        out += part
    return out


class LocalOnlyError(RuntimeError):
    """Raised when ``local_only=True`` cannot be satisfied by any local ASR provider."""

    def __init__(self, message: str = "local_only=true requires an enabled local ASR provider", status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_local_provider(provider: BaseASRProvider) -> bool:
    return getattr(provider, "kind", "cloud") == "local"


class ProviderRegistry:
    """Manages all registered ASR providers, availability, and fallback orchestration."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.state_store = StateStore(config.resolved_state_dir())
        self._providers: dict[str, BaseASRProvider] = {}
        self._extra_openai_names: set[str] = set()
        self._build_default_providers()

    def _sync_extra_openai_endpoints(
        self, config: AppConfig, glossary_prompt: str | None
    ) -> None:
        desired: dict[str, Any] = {}
        for ep in config.openai_asr.extra_endpoints:
            pname = _extra_openai_provider_name(ep.name)
            if not pname:
                continue
            desired[pname] = ep

        for stale in list(self._extra_openai_names - desired.keys()):
            self._providers.pop(stale, None)

        for pname, ep_cfg in desired.items():
            existing = self._providers.get(pname)
            if isinstance(existing, OpenAICompatASRProvider):
                existing.config = ep_cfg
                existing.glossary_prompt = glossary_prompt
                existing.label = (
                    ep_cfg.label.strip()
                    if ep_cfg.label.strip()
                    else f"OpenAI-Compatible ASR ({pname})"
                )
            else:
                self._providers[pname] = OpenAICompatASRProvider(
                    ep_cfg,
                    name=pname,
                    label=ep_cfg.label or None,
                    glossary_prompt=glossary_prompt,
                )

        self._extra_openai_names = set(desired.keys())

    def _build_default_providers(self) -> None:
        whisper_prompt = build_whisper_initial_prompt(self.config.glossary)
        glossary_terms = parse_glossary(self.config.glossary).prompt_terms
        providers: list[BaseASRProvider] = [
            DoubaoProvider(self.state_store),
            WeTypeProvider(self.state_store),
            QwenProvider(self.state_store),
            BaiduProvider(self.state_store),
            IFlyProvider(),
            DashScopeProvider(self.config.dashscope_asr),
            DeepgramProvider(self.config.deepgram_asr, glossary_terms=glossary_terms),
            VolcengineASRProvider(self.config.volcengine_asr),
            OpenAICompatASRProvider(self.config.openai_asr, glossary_prompt=whisper_prompt),
            LocalWhisperProvider(self.config.local_whisper, glossary_prompt=whisper_prompt),
            LocalSenseVoiceProvider(self.config.local_sensevoice),
            LocalSherpaStreamingProvider(self.config.local_sherpa_streaming),
            LocalFunASRProvider(self.config.local_funasr),
            LocalMLXProvider(self.config.local_mlx, glossary_prompt=whisper_prompt),
        ]
        self._providers = {p.name: p for p in providers}
        self._sync_extra_openai_endpoints(self.config, whisper_prompt)

    def sync_config(self, config: AppConfig) -> None:
        self.config = config
        self.state_store = StateStore(config.resolved_state_dir())
        whisper_prompt = build_whisper_initial_prompt(config.glossary)
        glossary_terms = parse_glossary(config.glossary).prompt_terms

        if isinstance(self._providers.get("dashscope"), DashScopeProvider):
            self._providers["dashscope"].config = config.dashscope_asr  # type: ignore[attr-defined]
        if isinstance(self._providers.get("deepgram"), DeepgramProvider):
            self._providers["deepgram"].config = config.deepgram_asr  # type: ignore[attr-defined]
            self._providers["deepgram"].glossary_terms = glossary_terms  # type: ignore[attr-defined]
        if isinstance(self._providers.get("volcengine_asr"), VolcengineASRProvider):
            self._providers["volcengine_asr"].config = config.volcengine_asr  # type: ignore[attr-defined]
        if isinstance(self._providers.get("openai_compat"), OpenAICompatASRProvider):
            self._providers["openai_compat"].config = config.openai_asr  # type: ignore[attr-defined]
            self._providers["openai_compat"].glossary_prompt = whisper_prompt  # type: ignore[attr-defined]
        if isinstance(self._providers.get("local_whisper"), LocalWhisperProvider):
            self._providers["local_whisper"].config = config.local_whisper  # type: ignore[attr-defined]
            self._providers["local_whisper"].glossary_prompt = whisper_prompt  # type: ignore[attr-defined]
        if isinstance(self._providers.get("local_sensevoice"), LocalSenseVoiceProvider):
            self._providers["local_sensevoice"].config = config.local_sensevoice  # type: ignore[attr-defined]
        if isinstance(self._providers.get("local_sherpa_streaming"), LocalSherpaStreamingProvider):
            self._providers["local_sherpa_streaming"].config = config.local_sherpa_streaming  # type: ignore[attr-defined]
        if isinstance(self._providers.get("local_funasr"), LocalFunASRProvider):
            self._providers["local_funasr"].config = config.local_funasr  # type: ignore[attr-defined]
        if isinstance(self._providers.get("local_mlx"), LocalMLXProvider):
            self._providers["local_mlx"].config = config.local_mlx  # type: ignore[attr-defined]
            self._providers["local_mlx"].glossary_prompt = whisper_prompt  # type: ignore[attr-defined]

        self._sync_extra_openai_endpoints(config, whisper_prompt)

    def register(self, provider: BaseASRProvider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> BaseASRProvider:
        if name not in self._providers:
            known = ", ".join(self._providers.keys())
            raise KeyError(f"Unknown provider '{name}'. Available: {known}")
        return self._providers[name]

    def list_info(self) -> list[dict[str, Any]]:
        enabled_set = set(self.config.enabled_providers)
        items: list[dict[str, Any]] = []
        for p in self._providers.values():
            available, reason = p.is_available()
            items.append(
                {
                    "name": p.name,
                    "label": p.label,
                    "description": p.description,
                    "kind": getattr(p, "kind", "cloud"),
                    "requires_opus": p.requires_opus,
                    "supports_streaming": p.supports_streaming,
                    "enabled": p.name in enabled_set,
                    "available": available,
                    "unavailable_reason": reason,
                    "install_hint": getattr(p, "install_hint", None),
                }
            )
        return items

    def enabled_chain(self, *, local_only: bool = False) -> list[str]:
        """Return enabled & currently available providers in configured priority order."""
        chain: list[str] = []
        for name in self.config.enabled_providers:
            p = self._providers.get(name)
            if p is None:
                continue
            if local_only and not _is_local_provider(p):
                continue
            ok, _ = p.is_available()
            if ok:
                chain.append(name)
        return chain

    def streaming_chain(self) -> list[str]:
        """Return enabled & available streaming-capable providers in priority order."""
        chain: list[str] = []
        for name in self.enabled_chain():
            p = self._providers.get(name)
            if p is not None and p.supports_streaming:
                chain.append(name)
        return chain

    def resolve_streaming_candidates(self, provider_name: str = "auto") -> list[BaseASRProvider]:
        """Resolve streaming-capable candidate providers for WebSocket streaming."""
        selected = (provider_name or "").strip()
        if not selected or selected == "auto":
            chain = self.enabled_chain()
            if not chain:
                raise RuntimeError("No enabled and available ASR providers.")
            primary = self._providers[chain[0]]
            if not primary.supports_streaming:
                raise ValueError(
                    f"Primary auto provider '{chain[0]}' does not support streaming"
                )
            return [self._providers[n] for n in self.streaming_chain()]

        provider = self.get(selected)
        ok, reason = provider.is_available()
        if not ok:
            raise RuntimeError(f"Provider '{selected}' is unavailable: {reason}")
        if not provider.supports_streaming:
            raise ValueError(f"Provider '{selected}' does not support streaming")
        return [provider]

    async def _call_with_retries(
        self,
        provider: BaseASRProvider,
        pcm_bytes: bytes,
        sample_rate: int,
        timeout: float,
        retries: int,
    ) -> ASRResult:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                return await asyncio.to_thread(provider.transcribe, pcm_bytes, sample_rate, timeout)
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    await asyncio.sleep(min(0.5 * (2**attempt), 4.0))
        assert last_exc is not None
        raise last_exc

    async def _transcribe_chunked(
        self,
        chunks: list[AudioChunk],
        provider_name: str,
        sample_rate: int,
        on_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
        local_only: bool = False,
    ) -> tuple[ASRResult, list[dict[str, str]]]:
        t0 = time.monotonic()
        timeout = self.config.provider_timeout_seconds
        retries = max(0, int(self.config.chunk_retries))
        base_concurrency = max(1, int(self.config.chunk_concurrency))

        is_auto = not provider_name or provider_name == "auto"
        if is_auto:
            chain = self.enabled_chain(local_only=local_only)
            if not chain:
                if local_only:
                    raise LocalOnlyError(
                        "local_only=true requires an enabled local ASR provider",
                        status_code=503,
                    )
                raise RuntimeError("No enabled and available ASR providers.")
            first_kind = getattr(self._providers[chain[0]], "kind", "cloud")
            concurrency = 1 if first_kind == "local" else base_concurrency
        else:
            provider = self.get(provider_name)
            if local_only and not _is_local_provider(provider):
                raise LocalOnlyError(
                    f"local_only=true requires an enabled local ASR provider (provider '{provider_name}' is not local)",
                    status_code=400,
                )
            ok, reason = provider.is_available()
            if not ok:
                raise RuntimeError(f"Provider '{provider_name}' is unavailable: {reason}")
            chain = [provider_name]
            is_local = _is_local_provider(provider)
            concurrency = 1 if is_local else base_concurrency

        sem = asyncio.Semaphore(concurrency)
        total = len(chunks)
        done_count = 0
        attempts: list[dict[str, str]] = []

        async def run_chunk(chunk: AudioChunk) -> dict[str, Any]:
            nonlocal done_count
            async with sem:
                seg_text = ""
                seg_provider = chain[0]
                if not is_auto:
                    prov = self._providers[chain[0]]
                    res = await self._call_with_retries(prov, chunk.pcm_bytes, sample_rate, timeout, retries)
                    seg_text = res.text.strip()
                    seg_provider = res.provider
                else:
                    chunk_errors: list[dict[str, str]] = []
                    succeeded = False
                    had_empty_success = False
                    empty_provider = chain[0]
                    for name in chain:
                        prov = self._providers[name]
                        try:
                            res = await self._call_with_retries(
                                prov, chunk.pcm_bytes, sample_rate, timeout, retries
                            )
                            if res.text and res.text.strip():
                                seg_text = res.text.strip()
                                seg_provider = res.provider
                                succeeded = True
                                break
                            had_empty_success = True
                            empty_provider = res.provider
                            chunk_errors.append(
                                {"provider": name, "chunk": str(chunk.index), "error": "Empty transcription result"}
                            )
                        except Exception as exc:
                            chunk_errors.append({"provider": name, "chunk": str(chunk.index), "error": str(exc)})
                    attempts.extend(chunk_errors)
                    if not succeeded:
                        if had_empty_success:
                            seg_text = ""
                            seg_provider = empty_provider
                        else:
                            summary = "; ".join(f"{e['provider']}: {e['error']}" for e in chunk_errors)
                            raise RuntimeError(f"Chunk {chunk.index} failed across all providers ({summary})")

                segment: dict[str, Any] = {
                    "index": chunk.index,
                    "start_s": chunk.start_s,
                    "end_s": chunk.end_s,
                    "text": seg_text,
                    "provider": seg_provider,
                }
                done_count += 1
                if on_progress is not None:
                    on_progress(done_count, total, segment)
                return segment

        segments = list(await asyncio.gather(*(run_chunk(c) for c in chunks)))
        segments.sort(key=lambda s: int(s["index"]))

        if self.config.glossary:
            segments = apply_glossary_to_segments(segments, self.config.glossary)
            combined_text = apply_glossary_replacements(
                _join_chunk_texts([str(s["text"]) for s in segments]),
                self.config.glossary,
            )
        else:
            combined_text = _join_chunk_texts([str(s["text"]) for s in segments])
        provider_counts = Counter(str(s["provider"]) for s in segments if s.get("provider"))
        primary_provider = provider_counts.most_common(1)[0][0] if provider_counts else chain[0]
        latency_ms = int((time.monotonic() - t0) * 1000)

        result = ASRResult(
            text=combined_text,
            provider=primary_provider,
            latency_ms=latency_ms,
            extra={
                "chunks": len(chunks),
                "segments": segments,
            },
        )
        return result, attempts

    async def transcribe_single(
        self,
        pcm_bytes: bytes,
        provider_name: str = "auto",
        sample_rate: int = 16000,
        on_progress: Callable[[int, int, dict[str, Any]], None] | None = None,
        local_only: bool = False,
    ) -> tuple[ASRResult, list[dict[str, str]]]:
        """Transcribe using a named provider or auto-fallback chain.

        Automatically splits long audio on silence boundaries and transcribes
        chunks concurrently when duration exceeds ``chunk_threshold_seconds``.
        Returns (result, attempts) where attempts records any fallback errors.
        """
        chunks = split_pcm_on_silence(
            pcm_bytes,
            sample_rate=sample_rate,
            threshold_seconds=self.config.chunk_threshold_seconds,
            target_seconds=self.config.chunk_target_seconds,
            max_seconds=min(self.config.chunk_threshold_seconds, self.config.chunk_max_seconds),
            hard_max_seconds=self.config.chunk_max_seconds,
        )
        if len(chunks) > 1:
            return await self._transcribe_chunked(
                chunks,
                provider_name=provider_name,
                sample_rate=sample_rate,
                on_progress=on_progress,
                local_only=local_only,
            )

        timeout = self.config.provider_timeout_seconds
        if provider_name and provider_name != "auto":
            provider = self.get(provider_name)
            if local_only and not _is_local_provider(provider):
                raise LocalOnlyError(
                    f"local_only=true requires an enabled local ASR provider (provider '{provider_name}' is not local)",
                    status_code=400,
                )
            ok, reason = provider.is_available()
            if not ok:
                raise RuntimeError(f"Provider '{provider_name}' is unavailable: {reason}")
            result = await asyncio.to_thread(provider.transcribe, pcm_bytes, sample_rate, timeout)
            if self.config.glossary and result.text:
                result.text = apply_glossary_replacements(result.text, self.config.glossary)
            return result, []

        chain = self.enabled_chain(local_only=local_only)
        if not chain:
            if local_only:
                raise LocalOnlyError(
                    "local_only=true requires an enabled local ASR provider",
                    status_code=503,
                )
            raise RuntimeError("No enabled and available ASR providers.")

        attempts: list[dict[str, str]] = []
        for name in chain:
            provider = self._providers[name]
            try:
                result = await asyncio.to_thread(provider.transcribe, pcm_bytes, sample_rate, timeout)
                if result.text:
                    if self.config.glossary:
                        result.text = apply_glossary_replacements(result.text, self.config.glossary)
                    return result, attempts
                attempts.append({"provider": name, "error": "Empty transcription result"})
            except Exception as exc:
                attempts.append({"provider": name, "error": str(exc)})

        summary = "; ".join(f"{a['provider']}: {a['error']}" for a in attempts)
        raise RuntimeError(f"All ASR providers failed ({summary})")

    async def transcribe_many(
        self,
        pcm_bytes: bytes,
        provider_names: list[str],
        sample_rate: int = 16000,
        local_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Run multiple providers concurrently for side-by-side comparison."""
        if local_only:
            non_local = [
                n for n in provider_names
                if n in self._providers and not _is_local_provider(self._providers[n])
            ]
            if non_local:
                raise LocalOnlyError(
                    f"local_only=true requires an enabled local ASR provider (non-local requested: {', '.join(non_local)})",
                    status_code=400,
                )

        async def run_one(name: str) -> dict[str, Any]:
            if name not in self._providers:
                return {"provider": name, "ok": False, "error": f"Unknown provider '{name}'"}
            provider = self._providers[name]
            if local_only and not _is_local_provider(provider):
                return {
                    "provider": name,
                    "label": provider.label,
                    "ok": False,
                    "error": "local_only=true requires an enabled local ASR provider",
                }
            ok, reason = provider.is_available()
            if not ok:
                return {"provider": name, "ok": False, "error": reason or "Unavailable"}
            try:
                res, _ = await self.transcribe_single(
                    pcm_bytes,
                    provider_name=name,
                    sample_rate=sample_rate,
                    local_only=local_only,
                )
                item: dict[str, Any] = {
                    "provider": res.provider,
                    "label": provider.label,
                    "ok": True,
                    "text": res.text,
                    "raw_text": res.raw_text,
                    "latency_ms": res.latency_ms,
                }
                if res.extra.get("chunks"):
                    item["chunks"] = res.extra["chunks"]
                    item["segments"] = res.extra.get("segments", [])
                return item
            except Exception as exc:
                return {
                    "provider": name,
                    "label": provider.label,
                    "ok": False,
                    "error": str(exc),
                }

        return list(await asyncio.gather(*(run_one(n) for n in provider_names)))
