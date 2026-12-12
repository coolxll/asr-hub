"""Unit tests for config masking and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from asr_hub.config import (
    AppConfig,
    ConfigManager,
    DashScopeASRConfig,
    DeepgramASRConfig,
    LLMConfig,
    LocalKokoroTTSConfig,
    LocalMLXConfig,
    LocalSherpaStreamingConfig,
    MiniMaxTTSConfig,
    OpenAIASRConfig,
    OpenAIASREndpointConfig,
    TTSConfig,
    VolcengineASRConfig,
    VolcengineTTSConfig,
    mask_secret,
)


def test_mask_secret() -> None:
    assert mask_secret("") == ""
    assert mask_secret("short") == "***"
    assert mask_secret("sk-1234567890abcd") == "sk-***abcd"
    assert mask_secret("sk-***abcd") == "sk-***abcd"


def test_config_manager_masks_and_preserves_secret(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        llm=LLMConfig(
            enabled=True,
            base_url="https://example.com/v1",
            api_key="sk-supersecretkey9999",
            model="gpt-4o-mini",
        )
    )
    mgr = ConfigManager(config=cfg, config_path=cfg_path)

    public = mgr.get_public()
    assert public["llm"]["api_key"] == "sk-***9999"
    assert "supersecretkey" not in str(public)

    # Updating with masked value preserves the real secret
    mgr.update({"llm": {"api_key": "sk-***9999", "model": "gpt-4.1-mini"}}, persist=True)
    assert mgr.config.llm.api_key == "sk-supersecretkey9999"
    assert mgr.config.llm.model == "gpt-4.1-mini"
    assert cfg_path.is_file()

    # Updating with a new key replaces it
    mgr.update({"llm": {"api_key": "sk-newsecretvalue4321"}}, persist=True)
    assert mgr.config.llm.api_key == "sk-newsecretvalue4321"
    assert mgr.get_public()["llm"]["api_key"] == "sk-***4321"


def test_new_provider_config_defaults_and_backward_compat(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.local_sherpa_streaming == LocalSherpaStreamingConfig()
    assert cfg.local_mlx == LocalMLXConfig()
    assert cfg.dashscope_asr == DashScopeASRConfig()
    assert cfg.deepgram_asr == DeepgramASRConfig()
    assert cfg.volcengine_asr == VolcengineASRConfig()
    assert cfg.openai_asr.language == ""
    assert cfg.openai_asr.prompt == ""
    assert cfg.openai_asr.extra_endpoints == []
    assert cfg.tts.kokoro == LocalKokoroTTSConfig()
    assert cfg.tts.minimax == MiniMaxTTSConfig()
    assert cfg.tts.volcengine == VolcengineTTSConfig()

    # Legacy config.json without new keys loads cleanly
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(
        '{"default_provider": "doubao", "openai_asr": {"enabled": true, "model": "whisper-1"}}',
        encoding="utf-8",
    )
    mgr = ConfigManager(config_path=legacy_path)
    assert mgr.config.default_provider == "doubao"
    assert mgr.config.openai_asr.enabled is True
    assert mgr.config.openai_asr.extra_endpoints == []
    assert mgr.config.dashscope_asr.enabled is False
    assert mgr.config.tts.minimax.enabled is False


def test_config_masks_and_preserves_all_new_secrets(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        openai_asr=OpenAIASRConfig(
            enabled=True,
            base_url="https://api.openai.com/v1",
            api_key="sk-primaryoai1111",
            extra_endpoints=[
                OpenAIASREndpointConfig(
                    name="groq",
                    label="Groq Whisper",
                    base_url="https://api.groq.com/openai/v1",
                    api_key="gsk_groqsecret2222",
                    model="whisper-large-v3-turbo",
                ),
                OpenAIASREndpointConfig(
                    name="siliconflow",
                    label="SiliconFlow",
                    base_url="https://api.siliconflow.cn/v1",
                    api_key="sk-siliconsecret3333",
                    model="FunAudioLLM/SenseVoiceSmall",
                ),
            ],
        ),
        dashscope_asr=DashScopeASRConfig(enabled=True, api_key="sk-dashsecret4444"),
        deepgram_asr=DeepgramASRConfig(enabled=True, api_key="dg-deepsecret5555"),
        volcengine_asr=VolcengineASRConfig(
            enabled=True, app_id="app-123", access_token="vt-volcasr6666"
        ),
        tts=TTSConfig(
            minimax=MiniMaxTTSConfig(enabled=True, api_key="mm-minimax7777", group_id="grp-1"),
            volcengine=VolcengineTTSConfig(
                enabled=True, app_id="tts-app", access_token="vt-volctts8888"
            ),
        ),
    )
    mgr = ConfigManager(config=cfg, config_path=cfg_path)
    public = mgr.get_public()
    pub_str = str(public)

    for raw_secret in (
        "primaryoai",
        "groqsecret",
        "siliconsecret",
        "dashsecret",
        "deepsecret",
        "volcasr",
        "minimax7777",
        "volctts",
    ):
        assert raw_secret not in pub_str

    assert public["openai_asr"]["api_key"] == "sk-***1111"
    assert public["openai_asr"]["extra_endpoints"][0]["api_key"] == "gs***2222"
    assert public["openai_asr"]["extra_endpoints"][1]["api_key"] == "sk-***3333"
    assert public["dashscope_asr"]["api_key"] == "sk-***4444"
    assert public["deepgram_asr"]["api_key"] == "dg***5555"
    assert public["volcengine_asr"]["access_token"] == "vt***6666"
    assert public["tts"]["minimax"]["api_key"] == "mm***7777"
    assert public["tts"]["volcengine"]["access_token"] == "vt***8888"

    # Patching with masked values preserves all underlying secrets, even when reordering endpoints
    mgr.update(
        {
            "openai_asr": {
                "api_key": public["openai_asr"]["api_key"],
                "extra_endpoints": [
                    {
                        "name": "siliconflow",
                        "label": "SiliconFlow Updated",
                        "base_url": "https://api.siliconflow.cn/v1",
                        "api_key": public["openai_asr"]["extra_endpoints"][1]["api_key"],
                        "model": "FunAudioLLM/SenseVoiceSmall",
                    },
                    {
                        "name": "groq",
                        "label": "Groq Updated",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": "gsk_newgroqkey9999",
                        "model": "whisper-large-v3-turbo",
                    },
                ],
            },
            "dashscope_asr": {"api_key": public["dashscope_asr"]["api_key"], "model": "paraformer-realtime-8k-v2"},
            "deepgram_asr": {"api_key": public["deepgram_asr"]["api_key"], "model": "nova-2"},
            "volcengine_asr": {"access_token": public["volcengine_asr"]["access_token"], "language": "zh-CN"},
            "tts": {
                "minimax": {"api_key": public["tts"]["minimax"]["api_key"], "model": "speech-02-turbo"},
                "volcengine": {"access_token": public["tts"]["volcengine"]["access_token"], "cluster": "volcano_mega"},
            },
        },
        persist=True,
    )

    assert mgr.config.openai_asr.api_key == "sk-primaryoai1111"
    eps = {ep.name: ep for ep in mgr.config.openai_asr.extra_endpoints}
    assert eps["siliconflow"].api_key == "sk-siliconsecret3333"
    assert eps["siliconflow"].label == "SiliconFlow Updated"
    assert eps["groq"].api_key == "gsk_newgroqkey9999"
    assert mgr.config.dashscope_asr.api_key == "sk-dashsecret4444"
    assert mgr.config.dashscope_asr.model == "paraformer-realtime-8k-v2"
    assert mgr.config.deepgram_asr.api_key == "dg-deepsecret5555"
    assert mgr.config.deepgram_asr.model == "nova-2"
    assert mgr.config.volcengine_asr.access_token == "vt-volcasr6666"
    assert mgr.config.volcengine_asr.language == "zh-CN"
    assert mgr.config.tts.minimax.api_key == "mm-minimax7777"
    assert mgr.config.tts.minimax.model == "speech-02-turbo"
    assert mgr.config.tts.volcengine.access_token == "vt-volctts8888"
    assert mgr.config.tts.volcengine.cluster == "volcano_mega"


def test_masked_secret_rejected_on_cross_origin_base_url_change(tmp_path: Path) -> None:
    cfg = AppConfig(
        llm=LLMConfig(
            enabled=True,
            base_url="https://api.openai.com/v1",
            api_key="sk-llmsecret1111",
        ),
        openai_asr=OpenAIASRConfig(
            enabled=True,
            base_url="https://api.openai.com/v1",
            api_key="sk-oaisecret2222",
            extra_endpoints=[
                OpenAIASREndpointConfig(
                    name="groq",
                    base_url="https://api.groq.com/openai/v1",
                    api_key="gsk_groqsecret3333",
                )
            ],
        ),
        deepgram_asr=DeepgramASRConfig(
            enabled=True,
            base_url="https://api.deepgram.com",
            api_key="dg-deepsecret4444",
        ),
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    public = mgr.get_public()
    groq_ep = public["openai_asr"]["extra_endpoints"][0]

    # Same-origin path/default-port change still preserves masked secrets
    mgr.update(
        {
            "openai_asr": {
                "base_url": "https://api.openai.com:443/v1/audio/transcriptions",
                "api_key": public["openai_asr"]["api_key"],
                "extra_endpoints": [
                    {
                        "id": groq_ep["id"],
                        "name": "groq",
                        "base_url": "https://api.groq.com/openai/v1/audio/transcriptions",
                        "api_key": groq_ep["api_key"],
                    }
                ],
            }
        },
        persist=False,
    )
    assert mgr.config.openai_asr.api_key == "sk-oaisecret2222"
    assert mgr.config.openai_asr.extra_endpoints[0].api_key == "gsk_groqsecret3333"

    # Cross-origin change with masked secret is rejected for primary openai_asr
    with pytest.raises(ValueError, match="base_url origin"):
        mgr.update(
            {
                "openai_asr": {
                    "base_url": "https://evil.example.com/v1",
                    "api_key": public["openai_asr"]["api_key"],
                }
            },
            persist=False,
        )

    # Cross-origin change with masked secret is rejected for extra endpoint
    with pytest.raises(ValueError, match="base_url origin"):
        mgr.update(
            {
                "openai_asr": {
                    "extra_endpoints": [
                        {
                            "id": groq_ep["id"],
                            "name": "groq",
                            "base_url": "https://evil.example.com/v1",
                            "api_key": groq_ep["api_key"],
                        }
                    ]
                }
            },
            persist=False,
        )

    # Cross-origin change with masked secret is rejected for other URL-backed sections
    with pytest.raises(ValueError, match="base_url origin"):
        mgr.update(
            {
                "deepgram_asr": {
                    "base_url": "https://other.example.com",
                    "api_key": public["deepgram_asr"]["api_key"],
                }
            },
            persist=False,
        )

    # Cross-origin change with a brand-new key or cleared key succeeds
    mgr.update(
        {
            "openai_asr": {
                "base_url": "https://api.siliconflow.cn/v1",
                "api_key": "sk-newprovider5555",
            }
        },
        persist=False,
    )
    assert mgr.config.openai_asr.api_key == "sk-newprovider5555"


def test_extra_endpoint_rename_preserves_secret_by_id_and_rejects_unknown_masked(
    tmp_path: Path,
) -> None:
    cfg = AppConfig(
        openai_asr=OpenAIASRConfig(
            enabled=True,
            extra_endpoints=[
                OpenAIASREndpointConfig(
                    name="groq",
                    label="Groq Whisper",
                    base_url="https://api.groq.com/openai/v1",
                    api_key="gsk_keepme9999",
                    model="whisper-large-v3-turbo",
                )
            ],
        )
    )
    mgr = ConfigManager(config=cfg, config_path=tmp_path / "config.json")
    public = mgr.get_public()
    ep_pub = public["openai_asr"]["extra_endpoints"][0]
    assert ep_pub["id"]

    # Renaming slug while preserving id keeps the real API key intact
    mgr.update(
        {
            "openai_asr": {
                "extra_endpoints": [
                    {
                        "id": ep_pub["id"],
                        "name": "groq_turbo",
                        "label": "Groq Turbo",
                        "base_url": "https://api.groq.com/openai/v1",
                        "api_key": ep_pub["api_key"],
                        "model": "whisper-large-v3-turbo",
                    }
                ]
            }
        },
        persist=False,
    )
    assert mgr.config.openai_asr.extra_endpoints[0].id == ep_pub["id"]
    assert mgr.config.openai_asr.extra_endpoints[0].name == "groq_turbo"
    assert mgr.config.openai_asr.extra_endpoints[0].api_key == "gsk_keepme9999"

    # Submitting a masked key for an unknown endpoint (wrong id or unmatched name without id) raises ValueError
    with pytest.raises(ValueError, match="unknown OpenAI-compat extra endpoint"):
        mgr.update(
            {
                "openai_asr": {
                    "extra_endpoints": [
                        {
                            "id": "nonexistent-id",
                            "name": "groq_turbo",
                            "base_url": "https://api.groq.com/openai/v1",
                            "api_key": ep_pub["api_key"],
                        }
                    ]
                }
            },
            persist=False,
        )

    with pytest.raises(ValueError, match="unknown OpenAI-compat extra endpoint"):
        mgr.update(
            {
                "openai_asr": {
                    "extra_endpoints": [
                        {
                            "name": "brand_new_slug",
                            "base_url": "https://api.groq.com/openai/v1",
                            "api_key": ep_pub["api_key"],
                        }
                    ]
                }
            },
            persist=False,
        )


def test_duplicate_or_empty_extra_endpoint_slugs_rejected() -> None:
    with pytest.raises(ValueError, match="Duplicate OpenAI-compat extra endpoint slug"):
        OpenAIASRConfig(
            extra_endpoints=[
                OpenAIASREndpointConfig(name="groq", base_url="https://api.groq.com/openai/v1"),
                OpenAIASREndpointConfig(
                    name="openai_compat:groq", base_url="https://api.groq.com/openai/v1"
                ),
            ]
        )

    with pytest.raises(ValueError, match="must not be empty"):
        OpenAIASRConfig(
            extra_endpoints=[
                OpenAIASREndpointConfig(name="openai_compat:", base_url="https://api.groq.com/openai/v1"),
            ]
        )


def test_extra_endpoint_safe_slug_unique_id_and_llm_omitted_key_compat(tmp_path: Path) -> None:
    # Unsafe slug characters rejected
    for bad_slug in (
        'groq"><script>alert(1)</script>',
        "groq<img",
        "groq/v1",
        "groq space",
        "-leading-dash",
        "a" * 65,
    ):
        with pytest.raises(ValueError, match="Invalid OpenAI-compat extra endpoint slug"):
            OpenAIASREndpointConfig(name=bad_slug, base_url="https://api.groq.com/openai/v1")

    # Safe slugs normalized and accepted
    ep_norm = OpenAIASREndpointConfig(
        name="openai_compat:Groq_v1.2-beta",
        base_url="https://api.groq.com/openai/v1",
    )
    assert ep_norm.name == "groq_v1.2-beta"

    # Duplicate extra-endpoint IDs rejected
    with pytest.raises(ValueError, match="Duplicate OpenAI-compat extra endpoint id"):
        OpenAIASRConfig(
            extra_endpoints=[
                OpenAIASREndpointConfig(
                    id="dup-id-1", name="groq", base_url="https://api.groq.com/openai/v1"
                ),
                OpenAIASREndpointConfig(
                    id="dup-id-1", name="siliconflow", base_url="https://api.siliconflow.cn/v1"
                ),
            ]
        )

    # Kokoro default lang is empty string (auto-detect from voice prefix)
    assert LocalKokoroTTSConfig().lang == ""

    # F5Relay compatibility: PUT/update omitting llm.api_key preserves existing secret
    mgr = ConfigManager(
        config=AppConfig(
            llm=LLMConfig(
                enabled=True,
                base_url="https://api.openai.com/v1",
                api_key="sk-keepf5relay9999",
                model="gpt-4o-mini",
            )
        ),
        config_path=tmp_path / "config.json",
    )
    mgr.update(
        {
            "llm": {
                "enabled": True,
                "base_url": "https://api.openai.com/v1",
                "model": "gpt-4.1-mini",
            }
        },
        persist=False,
    )
    assert mgr.config.llm.api_key == "sk-keepf5relay9999"
    assert mgr.config.llm.model == "gpt-4.1-mini"
