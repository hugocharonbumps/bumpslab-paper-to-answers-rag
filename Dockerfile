# The API server (`atlas serve`). Built by `docker compose up`.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14 /uv /usr/local/bin/uv

# libgl1/libglib2.0-0: OpenCV, which the OCR engine loads.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

# `--extra local` adds the models that run on this machine instead of an API.
ARG UV_SYNC_ARGS=""

# Dependencies first: this layer is rebuilt only when the lock file changes.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project ${UV_SYNC_ARGS}
COPY src ./src
RUN uv sync --frozen --no-dev ${UV_SYNC_ARGS}

ENV PATH="/app/.venv/bin:${PATH}" \
    # Everything that must survive a restart lives under /data (a volume):
    # the catalogue, the deposited files, and the parsing models downloaded on
    # first use.
    DATABASE_URL="sqlite+aiosqlite:////data/atlas.db" \
    CORPUS_PATH="/data/files" \
    HF_HOME="/data/models"

VOLUME /data
EXPOSE 8000
CMD ["atlas", "serve", "--host", "0.0.0.0", "--port", "8000"]
