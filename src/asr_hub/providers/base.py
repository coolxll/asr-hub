"""Base interfaces for ASR providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
import queue
import threading
from typing import Any


@dataclass(slots=True)
class ASRResult:
    text: str
    provider: str
    latency_ms: int = 0
    raw_text: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class BaseASRProvider(ABC):
    name: str
    label: str
    description: str
    requires_opus: bool = False
    supports_streaming: bool = False

    def is_available(self) -> tuple[bool, str | None]:
        """Return (available, reason_if_unavailable)."""
        return True, None

    @abstractmethod
    def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        timeout: float = 45.0,
    ) -> ASRResult:
        """Transcribe 16-bit mono PCM audio and return an ASRResult."""

    def stream_transcribe(
        self,
        audio_queue: queue.Queue[bytes | None],
        on_partial: Callable[[str], None],
        sample_rate: int = 16000,
        timeout: float = 45.0,
        cancel_event: threading.Event | None = None,
    ) -> ASRResult:
        """Transcribe streaming 16-bit mono PCM chunks from audio_queue until None sentinel."""
        raise NotImplementedError(f"Provider '{self.name}' does not support streaming")
