# AGENTS.md — asr-hub

Cross-platform modular ASR & TTS hub (Python >= 3.10, `uv`, FastAPI, Pydantic Settings).

## Architecture

- `src/asr_hub/cli.py`: `asr-hub` CLI (`serve`, `providers`, `transcribe`, `speak`, `download-diarization-models`).
- `src/asr_hub/server.py`: FastAPI `create_app()` exposing OpenAI-compat `/v1/audio/{transcriptions,speech}`, extended `/api/*`, WebSocket `/ws/transcribe`, SSE `/api/jobs/{id}/events`, and optional static Web UI (`src/asr_hub/static/index.html`).
- `src/asr_hub/config.py`: `AppConfig` (`ASR_HUB_*` env vars, `__` nested delimiter), `ConfigManager`, secret masking (`mask_secret`), and masked-secret preservation on updates.
- `src/asr_hub/providers/` & `src/asr_hub/tts/`: `ProviderRegistry` & `TTSRegistry` managing zero-config cloud IME, official streaming, OpenAI-compat multi-endpoint (`openai_compat:<slug>`), and optional local engines.
- `src/asr_hub/audio.py` & `chunker.py`: Audio decoding to 16kHz 16-bit mono PCM and silence-aware long-audio chunking.
- `src/asr_hub/jobs.py`, `history.py`, `exporter.py`, `glossary.py`, `llm/refiner.py`, `diarization/`: Async job orchestration, SQLite history (`history.db`), txt/md/srt/vtt export, glossary prompt/replacement, LLM post-processing, and ONNX speaker diarization.

## Commands

```bash
# Install core + dev dependencies (never use bare pip)
uv sync
# Optional local engines: local-whisper | local-sensevoice | local-funasr | local-mlx | local-kokoro | diarize | local-all
uv sync --extra local-whisper

# Lint & tests (required green before handoff)
uv run ruff check src tests
uv run pytest

# Run CLI / API-only server
uv run asr-hub providers --json
uv run asr-hub serve --no-ui --host 127.0.0.1 --port 8765
```

## Interface & Safety Invariants

1. **Lazy Optional Dependencies**: Local ML/diarization libraries (`faster-whisper`, `sherpa-onnx`, `funasr`, `mlx-whisper`, `kokoro-onnx`, `torch`, `numpy`) must stay lazily imported inside provider/engine code paths so core install and tests pass without extras.
2. **PCM Audio Contract**: All ASR providers consume 16kHz, 16-bit signed little-endian mono PCM bytes produced by `audio.normalize_audio` / `load_pcm_from_file`.
3. **Secret Hygiene**: Never print, log, or commit real API keys, tokens, `.env`, or `config.json`. Any new credential field in `AppConfig` must be masked in `AppConfig.to_public_dict()` and handled in `_preserve_masked_secrets()` (blocking masked-key reuse across changed `base_url` origins).
4. **CLI AX Contract**:
   - High-frequency commands (`providers`, `transcribe`, `speak`, `download-diarization-models`) must support `--json` with pure JSON on `stdout`.
   - All logs, chunk progress, uvicorn logs, and errors go strictly to `stderr`; in `--json` mode, errors (including `argparse` validation failures) emit structured JSON (`{"ok": false, "error": {...}}`) to `stderr`.
   - Preserve semantic exit codes: `0` OK, `1` runtime/audio, `2` usage/validation, `3` not found, `4` auth/config/provider unavailable, `5` upstream/network/timeout.
5. **OpenAI API Compatibility**: Keep `POST /v1/audio/transcriptions` (`json`/`text`/`verbose_json`, unknown `model` -> `auto`) and `POST /v1/audio/speech` drop-in compatible with OpenAI SDKs.
6. **Tests**: Add unit tests in `tests/` using fakes/mocks (no live network calls in default test runs). Keep `tests/test_cli.py` covering `--json`, stderr purity, and exit codes whenever CLI flags change.
