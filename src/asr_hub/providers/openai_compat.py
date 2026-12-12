"""Optional OpenAI-compatible remote ASR provider."""

from __future__ import annotations

import io
import time
import wave

import httpx

from asr_hub.config import OpenAIASRConfig, OpenAIASREndpointConfig
from asr_hub.providers.base import ASRResult, BaseASRProvider


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class OpenAICompatASRProvider(BaseASRProvider):
    name = "openai_compat"
    label = "OpenAI-Compatible ASR"
    description = "Remote OpenAI-compatible /audio/transcriptions endpoint (optional)"
    kind = "remote"
    install_hint: str | None = None

    def __init__(
        self,
        config: OpenAIASRConfig | OpenAIASREndpointConfig,
        name: str = "openai_compat",
        label: str | None = None,
        glossary_prompt: str | None = None,
    ) -> None:
        self.config = config
        self.name = (name or "openai_compat").strip() or "openai_compat"
        if label is not None and label.strip():
            self.label = label.strip()
        elif isinstance(config, OpenAIASREndpointConfig) and config.label.strip():
            self.label = config.label.strip()
        elif self.name != "openai_compat":
            self.label = f"OpenAI-Compatible ASR ({self.name})"
        else:
            self.label = type(self).label
        self.glossary_prompt = glossary_prompt

    def is_available(self) -> tuple[bool, str | None]:
        if not self.config.enabled:
            return False, f"Disabled in config (enable {self.name} and set base_url)"
        if not (self.config.base_url or "").strip():
            return False, f"Missing base_url for {self.name}"
        return True, None

    @staticmethod
    def _build_url(base_url: str) -> str:
        base = base_url.strip().rstrip("/")
        if base.endswith("/audio/transcriptions"):
            return base
        return f"{base}/audio/transcriptions"

    def _build_prompt(self) -> str:
        parts: list[str] = []
        cfg_prompt = (getattr(self.config, "prompt", "") or "").strip()
        if cfg_prompt:
            parts.append(cfg_prompt)
        glossary = (self.glossary_prompt or "").strip()
        if glossary and glossary not in parts:
            parts.append(glossary)
        return "\n".join(parts)

    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        ok, reason = self.is_available()
        if not ok:
            raise RuntimeError(reason or "OpenAI-compatible ASR provider is not configured")

        t0 = time.monotonic()
        url = self._build_url(self.config.base_url)
        headers: dict[str, str] = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        wav_bytes = _pcm_to_wav(pcm_bytes, sample_rate=sample_rate)
        req_timeout = min(timeout, self.config.timeout_seconds)

        form_data: dict[str, str] = {
            "model": self.config.model,
            "response_format": "json",
        }
        language = (getattr(self.config, "language", "") or "").strip()
        if language:
            form_data["language"] = language
        prompt = self._build_prompt()
        if prompt:
            form_data["prompt"] = prompt

        with httpx.Client(timeout=req_timeout) as client:
            resp = client.post(
                url,
                headers=headers,
                files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                data=form_data,
            )
            resp.raise_for_status()
            payload = resp.json()

        text = str(payload.get("text", "")).strip()
        latency_ms = int((time.monotonic() - t0) * 1000)
        return ASRResult(text=text, provider=self.name, latency_ms=latency_ms)
