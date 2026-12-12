"""Unit tests for config masking and persistence."""

from __future__ import annotations

from pathlib import Path

from asr_hub.config import AppConfig, ConfigManager, LLMConfig, mask_secret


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
