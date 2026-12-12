FROM python:3.12-slim

ARG ASR_EXTRAS=""
ARG TORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    ASR_HUB_HOST=0.0.0.0 \
    ASR_HUB_PORT=8765

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libopus0 libsndfile1 ca-certificates curl && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN case ",${ASR_EXTRAS}," in \
      *,local-funasr,*|*,local-all,*) \
        uv pip install --no-cache --index-url "${TORCH_CPU_INDEX}" torch torchaudio && \
        uv pip install --no-cache soundfile ".[${ASR_EXTRAS}]" ;; \
      *) \
        if [ -n "$ASR_EXTRAS" ]; then \
          uv pip install --no-cache ".[${ASR_EXTRAS}]"; \
        else \
          uv pip install --no-cache "."; \
        fi ;; \
    esac

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8765/health || exit 1

CMD ["asr-hub", "serve", "--host", "0.0.0.0", "--port", "8765"]
