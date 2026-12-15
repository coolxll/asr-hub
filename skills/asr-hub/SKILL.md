---
name: asr-hub
description: Transcribe audio/video, synthesize speech (TTS), and manage async transcription jobs, SSE progress streams, and history via asr-hub CLI (--json) or OpenAI-compatible HTTP APIs.
---

# asr-hub Agent Invocation Guide

Choose **CLI `--json`** for one-shot local files without a running server; choose **HTTP/SSE API** for long audio, SHA deduplication, history/re-refine/export, or OpenAI SDK interoperability.

## 1. CLI `--json` Strategy (Preferred for Local One-Shot Tasks)

Always pass `--json`: `stdout` emits pure JSON; logs, chunk progress, and structured errors (`{"ok": false, "error": {...}}`) go strictly to `stderr`.

```bash
# Discover available ASR / TTS providers first
uv run asr-hub providers --json
uv run asr-hub providers --tts --json

# Transcribe local audio/video (auto fallback, optional local-only / LLM / export)
uv run asr-hub transcribe sample.wav --json
uv run asr-hub transcribe meeting.m4a --provider auto --llm-mode polish --format srt -o meeting.srt --json

# Synthesize speech to file + JSON metadata (never combine `-o -` with `--json`)
uv run asr-hub speak "Hello from asr-hub" -o hello.mp3 --voice alloy --json

# Ensure speaker diarization ONNX models are downloaded
uv run asr-hub download-diarization-models --json
```

### Exit Code Handling

- `0`: Success — parse `stdout` as JSON.
- `1`: Runtime/audio decode failure — inspect `stderr` JSON `error.message` (corrupt/empty file).
- `2`: Usage/validation error — fix flags/config; do not blind-retry.
- `3`: Input file or `--config` path not found — verify path.
- `4`: Auth/config/provider unavailable — check `providers --json`, optional deps, or credentials.
- `5`: Upstream/network/timeout error — safe to retry with backoff or switch `--provider`.

## 2. OpenAI-Compatible HTTP API

Start API-only server when needed: `uv run asr-hub serve --no-ui --host 127.0.0.1 --port 8765`.
Verify liveness first: `curl -sf http://127.0.0.1:8765/health`.

```bash
# OpenAI-compatible ASR (response_format: json | text | verbose_json; unknown model -> auto)
curl -sf http://127.0.0.1:8765/v1/audio/transcriptions \
  -F file=@sample.wav -F model=auto -F response_format=verbose_json

# OpenAI-compatible TTS (binary audio; check X-TTS-Provider / X-TTS-Voice headers)
curl -sf http://127.0.0.1:8765/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Hello","voice":"alloy","response_format":"mp3","speed":1.0}' \
  -o speech.mp3
```

For extended single-provider options (e.g. `-F provider=auto -F diarize=true`) or multi-provider comparison (`-F providers=doubao,wetype,qwen`, which ignores `diarize`), use `POST /api/transcribe`; both modes accept `-F local_only=true` and `-F llm_mode=summary`.

## 3. Async Jobs, SSE Progress & History API

Use `/api/jobs` for long recordings to avoid HTTP timeouts and benefit from SQLite persistence and content-hash deduplication (`force=true` bypasses cache).

```bash
# 1) Submit job (202 Accepted, or 200 OK with cached=true)
JOB_ID=$(curl -sf http://127.0.0.1:8765/api/jobs \
  -F file=@meeting.m4a -F provider=auto -F llm_mode=none | jq -r '.job_id')

# 2) Stream SSE events (`status`, `progress`, `done`, `error`) until terminal frame
curl -sN "http://127.0.0.1:8765/api/jobs/${JOB_ID}/events"
# Or poll snapshot: curl -sf "http://127.0.0.1:8765/api/jobs/${JOB_ID}"

# 3) Query, re-refine, export (txt|md|srt|vtt), or delete history
curl -sf "http://127.0.0.1:8765/api/history?q=meeting&limit=20"
curl -sf -X POST "http://127.0.0.1:8765/api/history/${JOB_ID}/refine" \
  -H "Content-Type: application/json" -d '{"llm_mode":"summary"}'
curl -sf "http://127.0.0.1:8765/api/history/${JOB_ID}/export?format=srt" -o meeting.srt
```

## 4. Safety & Config Hygiene

- `GET /api/config` always masks secrets (`***`); never print or persist raw keys/tokens in logs or artifacts.
- Prefer `--local-only` / `local_only=true` when handling sensitive audio that must not leave the host.
