# asr-hub

Cross-platform, modular Python ASR & TTS hub with zero-config cloud IME protocols, real-time WebSocket streaming, optional local CPU-friendly engines, OpenAI-compatible `/v1/audio/transcriptions` & `/v1/audio/speech` APIs, optional Web UI, and optional LLM post-processing.

> **Companion macOS Client:** Looking for a native macOS hotkey voice dictation app with floating live captions? Check out [**F5Relay**](https://github.com/coolxll/F5Relay), which connects directly to `asr-hub` (HTTP + `WS /ws/transcribe` + `/api/config` LLM sync) out of the box.

## Features

- **Zero-config Cloud IME ASR Providers** (pure Python, cross-platform macOS / Linux / Windows):
  - `doubao` — ByteDance Doubao IME (WSS + protobuf + Opus)
  - `wetype` — Tencent WeType IME (encrypted WSS + snappy + Opus)
  - `qwen` — Alibaba Qwen IME (WSS + raw PCM, no `libopus` required)
  - `baidu` — Baidu IME (chunked HTTPS + Opus)
  - `ifly` — iFlytek IME (IAT WSS + raw PCM, no `libopus` required)
- **Official Cloud Streaming ASR Providers** (real-time WebSocket & batch HTTP, bring-your-own API key):
  - `dashscope` — Alibaba Cloud DashScope (`paraformer-realtime-v2`, supports `vocabulary_id` and `language_hints`)
  - `deepgram` — Deepgram Nova (`nova-3`, supports `smart_format` and glossary `keyterm`)
  - `volcengine_asr` — Volcengine Doubao BigModel SAUC v3 streaming ASR
- **OpenAI-Compatible ASR & Multi-Endpoint Presets**:
  - `openai_compat` — Default OpenAI-compatible `/audio/transcriptions` endpoint (supports `language`, `prompt`, and glossary propagation)
  - `openai_compat:<slug>` — Multiple simultaneous named endpoints via `openai_asr.extra_endpoints` (e.g. OpenAI, Groq Whisper, SiliconFlow SenseVoice, Zhipu GLM-ASR; quick presets available in Web UI Settings)
- **Optional Local Offline ASR Providers** (lazy-imported, never required for core install):
  - `local_whisper` — Local CPU/GPU Whisper via `faster-whisper` (`uv sync --extra local-whisper`)
  - `local_sensevoice` — Local CPU SenseVoiceSmall ONNX via `sherpa-onnx` (`uv sync --extra local-sensevoice`)
  - `local_sherpa_streaming` — Local real-time streaming Paraformer / Zipformer via `sherpa-onnx` (`uv sync --extra local-sensevoice`)
  - `local_funasr` — Local FunASR (`iic/SenseVoiceSmall` / `paraformer-zh`, `uv sync --extra local-funasr`)
  - `local_mlx` — Local Apple Silicon MLX (`mlx-whisper` / `mlx-audio`, macOS arm64 only, `uv sync --extra local-mlx`)
- **OpenAI-Compatible & Extended API**:
  - `POST /v1/audio/transcriptions` (drop-in replacement for Whisper API clients)
  - `POST /api/transcribe` (single provider, priority-ordered `auto` fallback, or parallel multi-provider compare)
  - `WS /ws/transcribe` (real-time streaming ASR for live captions, used by [F5Relay](https://github.com/coolxll/F5Relay))
  - Async transcription jobs (`/api/jobs`), SQLite history, post-hoc LLM refinement, and multi-format export (`/api/history`)
- **OpenAI-Compatible & Multi-Provider TTS**:
  - `POST /v1/audio/speech` and `/api/tts/*` supporting:
    - Zero-config cloud: `edge`, `baidu_tts`, `google_tts`
    - Local offline: `local_sherpa_tts` (`uv sync --extra local-sensevoice`), `local_kokoro_tts` (`uv sync --extra local-kokoro`, includes `kokoro-onnx` + `misaki[zh]` for Kokoro v1.1 Chinese G2P)
    - Official / API-key cloud: `openai_compat_tts`, `mimo_tts`, `minimax_tts` (MiniMax Speech), `volcengine_tts` (Volcengine Doubao TTS)
- **Optional LLM Post-Processing**: OpenAI-compatible `/chat/completions` client with presets (`polish`, `summary`, `meeting`, `custom`).
- **Optional Zero-Build Web UI**: Drag-and-drop file upload, browser microphone recording, multi-engine compare, and settings drawer (`--no-ui` or `ASR_HUB_ENABLE_UI=false` to disable).

## Quick Start

### Prerequisites

- Python >= 3.10 & [`uv`](https://docs.astral.sh/uv/)
- `ffmpeg` (optional, required for non-16kHz-WAV formats like mp3/m4a/ogg/webm/mp4)
- `libopus` (optional, required for `doubao`, `wetype`, `baidu`; `qwen` and `ifly` work without it):
  - macOS: `brew install opus ffmpeg`
  - Debian/Ubuntu: `sudo apt-get install -y libopus0 ffmpeg`

### Install & Run

```bash
uv sync
uv run asr-hub serve
# Open http://127.0.0.1:8765
```

With optional local engines:

```bash
uv sync --extra local-whisper
# or: --extra local-sensevoice / --extra local-funasr / --extra local-kokoro / --extra local-all
# Apple Silicon (macOS arm64) MLX backend:
uv sync --extra local-mlx
```

API-only mode (no Web UI):

```bash
uv run asr-hub serve --no-ui --providers doubao,wetype,qwen
```

## CLI Usage

```bash
# List providers and availability
uv run asr-hub providers

# Transcribe a local file (auto fallback)
uv run asr-hub transcribe sample.m4a

# Specify provider + optional LLM polish + JSON output
uv run asr-hub transcribe sample.wav --provider doubao --llm-mode polish --json
```

## API Examples

### `curl` (OpenAI-compatible)

```bash
curl -s http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F model=auto \
  -F response_format=json
```

### `curl` (Multi-provider compare + LLM summary)

```bash
curl -s http://127.0.0.1:8765/api/transcribe \
  -F file=@sample.mp3 \
  -F providers=doubao,wetype,qwen \
  -F llm_mode=summary
```

### OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="not-needed")
with open("sample.wav", "rb") as f:
    res = client.audio.transcriptions.create(model="auto", file=f)
print(res.text)
```

## Configuration

Settings can be configured via environment variables (`ASR_HUB_*`), `~/.config/asr-hub/config.json` (or `./config.json`), or `PUT /api/config`:

- `ASR_HUB_HOST=127.0.0.1`, `ASR_HUB_PORT=8765`
- `ASR_HUB_ENABLE_UI=true`
- `ASR_HUB_DEFAULT_PROVIDER=auto`
- `ASR_HUB_LLM__ENABLED=true`
- `ASR_HUB_LLM__BASE_URL=https://api.openai.com/v1`
- `ASR_HUB_LLM__API_KEY=...`
- `ASR_HUB_LLM__MODEL=gpt-4o-mini`
- Official Cloud Streaming ASR:
  - `ASR_HUB_DASHSCOPE_ASR__ENABLED=true`, `ASR_HUB_DASHSCOPE_ASR__API_KEY=...`, `ASR_HUB_DASHSCOPE_ASR__MODEL=paraformer-realtime-v2`
  - `ASR_HUB_DEEPGRAM_ASR__ENABLED=true`, `ASR_HUB_DEEPGRAM_ASR__API_KEY=...`, `ASR_HUB_DEEPGRAM_ASR__MODEL=nova-3`
  - `ASR_HUB_VOLCENGINE_ASR__ENABLED=true`, `ASR_HUB_VOLCENGINE_ASR__APP_ID=...`, `ASR_HUB_VOLCENGINE_ASR__ACCESS_TOKEN=...`
- Local Streaming & Apple Silicon ASR:
  - `ASR_HUB_LOCAL_SHERPA_STREAMING__ENABLED=true`, `ASR_HUB_LOCAL_SHERPA_STREAMING__MODEL_DIR=/path/to/model`
  - `ASR_HUB_LOCAL_MLX__ENABLED=true`, `ASR_HUB_LOCAL_MLX__MODEL=mlx-community/whisper-large-v3-turbo`
- Additional TTS Providers:
  - `ASR_HUB_TTS__KOKORO__ENABLED=true`, `ASR_HUB_TTS__KOKORO__MODEL_PATH=...`, `ASR_HUB_TTS__KOKORO__VOICES_PATH=...`
  - `ASR_HUB_TTS__MINIMAX__ENABLED=true`, `ASR_HUB_TTS__MINIMAX__API_KEY=...`, `ASR_HUB_TTS__MINIMAX__GROUP_ID=...`
  - `ASR_HUB_TTS__VOLCENGINE__ENABLED=true`, `ASR_HUB_TTS__VOLCENGINE__APP_ID=...`, `ASR_HUB_TTS__VOLCENGINE__ACCESS_TOKEN=...`

### OpenAI-Compatible Multi-Endpoint Example (`config.json`)

You can configure multiple OpenAI-compatible ASR providers simultaneously (registered as `openai_compat:<name>`):

```json
{
  "openai_asr": {
    "enabled": true,
    "base_url": "https://api.openai.com/v1",
    "api_key": "YOUR_OPENAI_KEY",
    "model": "gpt-4o-mini-transcribe",
    "extra_endpoints": [
      {
        "name": "groq",
        "label": "Groq Whisper",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key": "YOUR_GROQ_KEY",
        "model": "whisper-large-v3-turbo"
      },
      {
        "name": "siliconflow",
        "label": "SiliconFlow SenseVoice",
        "base_url": "https://api.siliconflow.cn/v1",
        "api_key": "YOUR_SILICONFLOW_KEY",
        "model": "FunAudioLLM/SenseVoiceSmall"
      },
      {
        "name": "zhipu",
        "label": "Zhipu GLM-ASR",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key": "YOUR_ZHIPU_KEY",
        "model": "glm-asr"
      }
    ]
  }
}
```

API keys and access tokens are always masked in `GET /api/config` responses (`sk-***1234`).

## Docker

```bash
# Core image (includes ffmpeg + libopus0)
docker build -t asr-hub .
docker run -p 8765:8765 asr-hub

# With local faster-whisper baked in
docker build --build-arg ASR_EXTRAS=local-whisper -t asr-hub:whisper .
```

## Attribution & Disclaimer

- Cloud IME protocol implementations (`doubao`, `wetype`, `qwen`, `baidu`, `ifly`) are adapted for cross-platform use from [`yc-2018/DoubaoVoiceIME`](https://github.com/yc-2018/DoubaoVoiceIME).
- OpenAI-compatible ASR bridge design is inspired by [`kuxiaowo/wechat-asr-bridge`](https://github.com/kuxiaowo/wechat-asr-bridge).
- Cloud IME endpoints are third-party services intended for personal testing and learning; availability is not guaranteed. For production workloads, configure `openai_compat` or a local engine (`local_whisper` / `local_sensevoice` / `local_funasr`).
