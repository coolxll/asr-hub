"""Configuration management with env vars, optional JSON config file, and secret masking."""

from __future__ import annotations

import json
import os
import re
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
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


_SAFE_ENDPOINT_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def normalize_openai_endpoint_slug(raw_name: str) -> str:
    """Normalize an OpenAI-compatible extra endpoint slug (strip whitespace, lowercase, strip prefix)."""
    slug = (raw_name or "").strip().lower()
    if slug.startswith("openai_compat:"):
        slug = slug.split(":", 1)[1].strip()
    return slug


def _url_origin(url: str | None) -> tuple[str, str] | None:
    """Return normalized (scheme, netloc) origin for a URL, or None if empty/invalid."""
    raw = (url or "").strip()
    if not raw:
        return None
    parsed = urllib.parse.urlsplit(raw)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if not scheme or not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    default_ports = {"http": 80, "ws": 80, "https": 443, "wss": 443}
    if port is None or port == default_ports.get(scheme):
        netloc = hostname
    else:
        netloc = f"{hostname}:{port}"
    return (scheme, netloc)


def _same_url_origin(old_url: str | None, new_url: str | None) -> bool:
    old_raw = (old_url or "").strip()
    new_raw = (new_url or "").strip()
    if old_raw == new_raw:
        return True
    old_origin = _url_origin(old_raw)
    new_origin = _url_origin(new_raw)
    return old_origin is not None and old_origin == new_origin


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


class OpenAIASREndpointConfig(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str
    label: str = ""
    enabled: bool = True
    base_url: str = ""
    api_key: str = ""
    model: str = "whisper-1"
    language: str = ""
    prompt: str = ""
    timeout_seconds: float = 60.0

    @field_validator("id", mode="before")
    @classmethod
    def _ensure_id(cls, value: Any) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return uuid.uuid4().hex[:12]

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        slug = normalize_openai_endpoint_slug(value)
        if not slug:
            raise ValueError("OpenAI-compat extra endpoint name must not be empty.")
        if not _SAFE_ENDPOINT_SLUG_RE.fullmatch(slug):
            raise ValueError(
                f"Invalid OpenAI-compat extra endpoint slug '{slug}': "
                "must match ^[a-z0-9][a-z0-9._-]{0,63}$."
            )
        return slug


class OpenAIASRConfig(BaseModel):
    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = "whisper-1"
    language: str = ""
    prompt: str = ""
    timeout_seconds: float = 60.0
    extra_endpoints: list[OpenAIASREndpointConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_extra_endpoints(self) -> OpenAIASRConfig:
        seen_slugs: set[str] = set()
        seen_ids: set[str] = set()
        for ep in self.extra_endpoints:
            if ep.id in seen_ids:
                raise ValueError(f"Duplicate OpenAI-compat extra endpoint id '{ep.id}'.")
            seen_ids.add(ep.id)

            slug = normalize_openai_endpoint_slug(ep.name)
            if not slug:
                raise ValueError("OpenAI-compat extra endpoint name must not be empty.")
            if not _SAFE_ENDPOINT_SLUG_RE.fullmatch(slug):
                raise ValueError(
                    f"Invalid OpenAI-compat extra endpoint slug '{slug}': "
                    "must match ^[a-z0-9][a-z0-9._-]{0,63}$."
                )
            if slug in seen_slugs:
                raise ValueError(
                    f"Duplicate OpenAI-compat extra endpoint slug '{slug}' (provider 'openai_compat:{slug}')."
                )
            seen_slugs.add(slug)
        return self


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


class LocalSherpaStreamingConfig(BaseModel):
    enabled: bool = False
    model_dir: str = ""
    model_type: str = "auto"
    num_threads: int = 4
    decoding_method: str = "greedy_search"


class LocalMLXConfig(BaseModel):
    enabled: bool = False
    backend: str = "auto"
    model: str = "mlx-community/whisper-large-v3-turbo"
    language: str = ""
    initial_prompt: str = ""


class DashScopeASRConfig(BaseModel):
    enabled: bool = False
    api_key: str = ""
    base_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference"
    model: str = "paraformer-realtime-v2"
    vocabulary_id: str = ""
    language_hints: list[str] = Field(default_factory=lambda: ["zh", "en"])
    timeout_seconds: float = 45.0


class DeepgramASRConfig(BaseModel):
    enabled: bool = False
    api_key: str = ""
    base_url: str = "https://api.deepgram.com"
    model: str = "nova-3"
    language: str = "multi"
    smart_format: bool = True
    timeout_seconds: float = 45.0


class VolcengineASRConfig(BaseModel):
    enabled: bool = False
    app_id: str = ""
    access_token: str = ""
    resource_id: str = "volc.bigasr.sauc.duration"
    base_url: str = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel"
    language: str = ""
    timeout_seconds: float = 45.0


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


class LocalKokoroTTSConfig(BaseModel):
    enabled: bool = False
    model_path: str = ""
    voices_path: str = ""
    default_voice: str = "zf_xiaobei"
    lang: str = ""
    speed: float = 1.0


class MiniMaxTTSConfig(BaseModel):
    enabled: bool = False
    base_url: str = "https://api.minimax.chat"
    api_key: str = ""
    group_id: str = ""
    model: str = "speech-02-hd"
    default_voice: str = "male-qn-qingse"
    timeout_seconds: float = 60.0


class VolcengineTTSConfig(BaseModel):
    enabled: bool = False
    base_url: str = "https://openspeech.bytedance.com/api/v1/tts"
    app_id: str = ""
    access_token: str = ""
    cluster: str = "volcano_tts"
    default_voice: str = "BV001_streaming"
    timeout_seconds: float = 60.0


class TTSConfig(BaseModel):
    default_provider: str = "edge"
    default_voice: str = "zh-CN-XiaoxiaoNeural"
    enabled_providers: list[str] = Field(default_factory=lambda: list(DEFAULT_TTS_PROVIDERS))
    local_sherpa_model_dir: str = ""
    max_text_chars: int = 10000
    openai_compat: OpenAITTSConfig = Field(default_factory=OpenAITTSConfig)
    mimo: MiMoTTSConfig = Field(default_factory=MiMoTTSConfig)
    kokoro: LocalKokoroTTSConfig = Field(default_factory=LocalKokoroTTSConfig)
    minimax: MiniMaxTTSConfig = Field(default_factory=MiniMaxTTSConfig)
    volcengine: VolcengineTTSConfig = Field(default_factory=VolcengineTTSConfig)


class DiarizationConfig(BaseModel):
    enabled: bool = False
    engine: str = "sherpa_onnx"
    model_dir: str = ""
    segmentation_model: str = "pyannote-segmentation-3-0"
    embedding_model: str = "3dspeaker_speech_campplus_sv_zh-cn_16k-common"
    num_threads: int = 4
    provider: str = "cpu"

    # Offline global clustering parameters
    offline_threshold: float = 0.55
    min_duration_on: float = 0.30
    min_duration_off: float = 0.50
    merge_gap_seconds: float = 0.80
    max_segment_seconds: float = 25.0

    # Online VAD chunk alignment parameters
    online_enabled: bool = True
    online_assign_threshold: float = 0.58
    online_update_threshold: float = 0.72
    online_min_embed_seconds: float = 1.0
    online_min_new_speaker_seconds: float = 1.5
    online_intra_chunk_split_seconds: float = 3.5
    online_max_speakers: int = 12
    online_session_ttl_seconds: int = 3600

    # Future voiceprint extension hooks
    voiceprint_matching_enabled: bool = False
    voiceprint_match_threshold: float = 0.72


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
    local_sherpa_streaming: LocalSherpaStreamingConfig = Field(
        default_factory=LocalSherpaStreamingConfig
    )
    local_mlx: LocalMLXConfig = Field(default_factory=LocalMLXConfig)
    dashscope_asr: DashScopeASRConfig = Field(default_factory=DashScopeASRConfig)
    deepgram_asr: DeepgramASRConfig = Field(default_factory=DeepgramASRConfig)
    volcengine_asr: VolcengineASRConfig = Field(default_factory=VolcengineASRConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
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
        for ep in data["openai_asr"].get("extra_endpoints", []):
            if isinstance(ep, dict) and "api_key" in ep:
                ep["api_key"] = mask_secret(ep["api_key"])
        data["dashscope_asr"]["api_key"] = mask_secret(data["dashscope_asr"]["api_key"])
        data["deepgram_asr"]["api_key"] = mask_secret(data["deepgram_asr"]["api_key"])
        data["volcengine_asr"]["access_token"] = mask_secret(
            data["volcengine_asr"]["access_token"]
        )
        data["tts"]["openai_compat"]["api_key"] = mask_secret(
            data["tts"]["openai_compat"]["api_key"]
        )
        data["tts"]["mimo"]["api_key"] = mask_secret(data["tts"]["mimo"]["api_key"])
        data["tts"]["minimax"]["api_key"] = mask_secret(data["tts"]["minimax"]["api_key"])
        data["tts"]["volcengine"]["access_token"] = mask_secret(
            data["tts"]["volcengine"]["access_token"]
        )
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


def _preserve_section_secret(
    existing: dict[str, Any],
    incoming: dict[str, Any],
    secret_field: str,
    section_label: str,
) -> dict[str, Any]:
    sec = dict(incoming)
    incoming_val = sec.get(secret_field)
    if isinstance(incoming_val, str) and is_masked(incoming_val):
        if "base_url" in sec and not _same_url_origin(
            existing.get("base_url"), sec.get("base_url")
        ):
            raise ValueError(
                f"Cannot reuse masked {secret_field} for '{section_label}' after changing base_url origin; "
                "provide a new credential or clear it."
            )
        sec[secret_field] = existing.get(secret_field, "")
    return sec


def _preserve_masked_secrets(current: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = dict(patch)
    top_secret_fields = (
        ("llm", "api_key"),
        ("openai_asr", "api_key"),
        ("dashscope_asr", "api_key"),
        ("deepgram_asr", "api_key"),
        ("volcengine_asr", "access_token"),
    )
    for section, field in top_secret_fields:
        if isinstance(out.get(section), dict):
            existing_sec = current.get(section, {})
            if not isinstance(existing_sec, dict):
                existing_sec = {}
            out[section] = _preserve_section_secret(
                existing_sec, out[section], field, section
            )

    if isinstance(out.get("openai_asr"), dict) and isinstance(
        out["openai_asr"].get("extra_endpoints"), list
    ):
        sec = dict(out["openai_asr"])
        existing_by_id: dict[str, dict[str, Any]] = {}
        existing_by_slug: dict[str, dict[str, Any]] = {}
        for ep in current.get("openai_asr", {}).get("extra_endpoints", []):
            if not isinstance(ep, dict):
                continue
            ep_id = ep.get("id")
            if isinstance(ep_id, str) and ep_id.strip():
                existing_by_id[ep_id.strip()] = ep
            ep_name = ep.get("name")
            if isinstance(ep_name, str):
                slug = normalize_openai_endpoint_slug(ep_name)
                if slug:
                    existing_by_slug[slug] = ep

        preserved_eps: list[Any] = []
        for ep in sec["extra_endpoints"]:
            if not isinstance(ep, dict):
                preserved_eps.append(ep)
                continue
            ep_copy = dict(ep)
            incoming_key = ep_copy.get("api_key")
            if isinstance(incoming_key, str) and is_masked(incoming_key):
                raw_id = ep_copy.get("id")
                ep_id = raw_id.strip() if isinstance(raw_id, str) else ""
                matched_ep: dict[str, Any] | None = None
                if ep_id:
                    matched_ep = existing_by_id.get(ep_id)
                else:
                    slug = normalize_openai_endpoint_slug(str(ep_copy.get("name", "")))
                    if slug:
                        matched_ep = existing_by_slug.get(slug)
                if matched_ep is None:
                    raise ValueError(
                        f"Cannot preserve masked api_key for unknown OpenAI-compat extra endpoint "
                        f"'{ep_copy.get('name', '')}'; provide a new api_key."
                    )
                if "base_url" in ep_copy and not _same_url_origin(
                    matched_ep.get("base_url"), ep_copy.get("base_url")
                ):
                    raise ValueError(
                        f"Cannot reuse masked api_key for OpenAI-compat extra endpoint "
                        f"'{ep_copy.get('name', '')}' after changing base_url origin; "
                        "provide a new api_key or clear it."
                    )
                ep_copy["api_key"] = str(matched_ep.get("api_key", ""))
                if not ep_id and isinstance(matched_ep.get("id"), str) and matched_ep["id"].strip():
                    ep_copy["id"] = matched_ep["id"].strip()
            preserved_eps.append(ep_copy)
        sec["extra_endpoints"] = preserved_eps
        out["openai_asr"] = sec

    if isinstance(out.get("tts"), dict):
        tts_sec = dict(out["tts"])
        tts_secret_fields = (
            ("openai_compat", "api_key"),
            ("mimo", "api_key"),
            ("minimax", "api_key"),
            ("volcengine", "access_token"),
        )
        for sub, field in tts_secret_fields:
            if isinstance(tts_sec.get(sub), dict):
                existing_sub = current.get("tts", {}).get(sub, {})
                if not isinstance(existing_sub, dict):
                    existing_sub = {}
                tts_sec[sub] = _preserve_section_secret(
                    existing_sub, tts_sec[sub], field, f"tts.{sub}"
                )
        out["tts"] = tts_sec
    return out
