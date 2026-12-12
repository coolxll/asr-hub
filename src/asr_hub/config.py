"""Configuration management with env vars, optional JSON config file, and secret masking."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PROVIDERS = ["doubao", "wetype", "qwen", "baidu", "ifly"]
DEFAULT_TTS_PROVIDERS = ["edge", "baidu_tts", "google_tts"]
MASK_MARKER = "***"


def mask_secret(value: str) -> str:
    """Return a masked representation of an API key or secret."""
    if not value:
        return ""
    if MASK_MARKER in value:
        return value
    if len(value) <= 8:
        return MASK_MARKER
    prefix = value[:3] if value.startswith("sk-") else value[:2]
    return f"{prefix}{MASK_MARKER}{value[-4:]}"


def is_masked(value: str | None) -> bool:
    return bool(value) and MASK_MARKER in value


def default_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "asr-hub"
    return Path.home() / ".config" / "asr-hub"


def resolve_config_path(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env_path = os.environ.get("ASR_HUB_CONFIG_PATH")
    if env_path:
        return Path(env_path).expanduser()
    local_cfg = Path.cwd() / "config.json"
    if local_cfg.is_file():
        return local_cfg
    return default_config_dir() / "config.json"


class LLMConfig(BaseModel):
    enabled: bool = False
    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model: str = "gpt-4o-mini"
    default_mode: str = "none"
    timeout_seconds: float = 45.0
    temperature: float = 0.2
    max_single_pass_chars: int = 12000
    chunk_chars: int = 8000


class OpenAIASRConfig(BaseModel):
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = "whisper-1"
    timeout_seconds: float = 60.0


class LocalWhisperConfig(BaseModel):
    enabled: bool = False
    model: str = "small"
    device: str = "auto"
    compute_type: str = "int8"
    language: str = ""
    beam_size: int = 5
    vad_filter: bool = True
    cpu_threads: int = 0
    initial_prompt: str = ""


class LocalSenseVoiceConfig(BaseModel):
    enabled: bool = False
    model_dir: str = ""
    language: str = "auto"
    use_itn: bool = True
    num_threads: int = 4


class LocalFunASRConfig(BaseModel):
    enabled: bool = False
    model: str = "iic/SenseVoiceSmall"
    device: str = "cpu"
    hub: str = "ms"
    vad_model: str = "fsmn-vad"
    language: str = "auto"
    use_itn: bool = True


class OpenAITTSConfig(BaseModel):
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = "tts-1"
    timeout_seconds: float = 60.0


class MiMoTTSConfig(BaseModel):
    enabled: bool = False
    base_url: str = "https://token-plan-cn.xiaomimimo.com/v1"
    api_key: str = ""
    api_key_file: str = ""
    model: str = "mimo-v2.5-tts"
    default_voice: str = "mimo_default"
    style_prompt: str = ""
    timeout_seconds: float = 90.0


class TTSConfig(BaseModel):
    default_provider: str = "edge"
    default_voice: str = "zh-CN-XiaoxiaoNeural"
    enabled_providers: list[str] = Field(default_factory=lambda: list(DEFAULT_TTS_PROVIDERS))
    local_sherpa_model_dir: str = ""
    max_text_chars: int = 10000
    openai_compat: OpenAITTSConfig = Field(default_factory=OpenAITTSConfig)
    mimo: MiMoTTSConfig = Field(default_factory=MiMoTTSConfig)


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ASR_HUB_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8765
    enable_ui: bool = True
    enable_asr: bool = True
    enable_tts: bool = True
    default_provider: str = "auto"
    enabled_providers: list[str] = Field(default_factory=lambda: list(DEFAULT_PROVIDERS))
    max_upload_mb: int = 500
    provider_timeout_seconds: float = 45.0
    chunk_threshold_seconds: float = 40.0
    chunk_target_seconds: float = 30.0
    chunk_max_seconds: float = 45.0
    chunk_concurrency: int = 4
    chunk_retries: int = 2
    state_dir: str = ""
    config_path: str = ""
    db_path: str = ""
    glossary: list[str] = Field(default_factory=list)

    llm: LLMConfig = Field(default_factory=LLMConfig)
    openai_asr: OpenAIASRConfig = Field(default_factory=OpenAIASRConfig)
    local_whisper: LocalWhisperConfig = Field(default_factory=LocalWhisperConfig)
    local_sensevoice: LocalSenseVoiceConfig = Field(default_factory=LocalSenseVoiceConfig)
    local_funasr: LocalFunASRConfig = Field(default_factory=LocalFunASRConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)

    def resolved_state_dir(self) -> Path:
        if self.state_dir:
            return Path(self.state_dir).expanduser()
        return default_config_dir() / "state"

    def resolved_db_path(self, config_path: Path | None = None) -> Path:
        if self.db_path:
            return Path(self.db_path).expanduser()
        env_db = os.environ.get("ASR_HUB_DB_PATH")
        if env_db:
            return Path(env_db).expanduser()
        if config_path is not None:
            return config_path.expanduser().parent / "history.db"
        return default_config_dir() / "history.db"

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize config with secrets masked for API responses."""
        data = self.model_dump()
        data["llm"]["api_key"] = mask_secret(data["llm"]["api_key"])
        data["openai_asr"]["api_key"] = mask_secret(data["openai_asr"]["api_key"])
        data["tts"]["openai_compat"]["api_key"] = mask_secret(
            data["tts"]["openai_compat"]["api_key"]
        )
        data["tts"]["mimo"]["api_key"] = mask_secret(data["tts"]["mimo"]["api_key"])
        return data


class ConfigManager:
    """Loads, holds, updates, and optionally persists runtime AppConfig."""

    def __init__(self, config: AppConfig | None = None, config_path: Path | None = None):
        self.config_path = config_path or resolve_config_path(
            config.config_path if config and config.config_path else None
        )
        self.config = config or self._load_initial()

    def _load_initial(self) -> AppConfig:
        base = AppConfig()
        if self.config_path.is_file():
            try:
                raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    merged = _deep_merge(base.model_dump(), raw)
                    return AppConfig.model_validate(merged)
            except (OSError, ValueError):
                pass
        return base

    def get_public(self) -> dict[str, Any]:
        return self.config.to_public_dict()

    def update(self, patch: dict[str, Any], persist: bool = True) -> AppConfig:
        current = self.config.model_dump()
        sanitized = _preserve_masked_secrets(current, patch)
        merged = _deep_merge(current, sanitized)
        updated = AppConfig.model_validate(merged)
        self.config = updated
        if persist:
            self.save()
        return self.config

    def save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.config.model_dump(exclude={"config_path"})
        self.config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _preserve_masked_secrets(current: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(patch)
    for section in ("llm", "openai_asr"):
        if isinstance(out.get(section), dict):
            sec = dict(out[section])
            incoming_key = sec.get("api_key")
            if isinstance(incoming_key, str) and is_masked(incoming_key):
                sec["api_key"] = current.get(section, {}).get("api_key", "")
            out[section] = sec
    if isinstance(out.get("tts"), dict):
        tts_sec = dict(out["tts"])
        for sub in ("openai_compat", "mimo"):
            if isinstance(tts_sec.get(sub), dict):
                sub_cfg = dict(tts_sec[sub])
                incoming_key = sub_cfg.get("api_key")
                if isinstance(incoming_key, str) and is_masked(incoming_key):
                    sub_cfg["api_key"] = (
                        current.get("tts", {}).get(sub, {}).get("api_key", "")
                    )
                tts_sec[sub] = sub_cfg
        out["tts"] = tts_sec
    return out
