# CUDA wheels include their runtime libraries; the host supplies the NVIDIA driver.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra server-cuda --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --extra server-cuda --no-editable

RUN useradd --system --no-create-home --uid 10001 zerotts
USER zerotts
ENV PATH="/app/.venv/bin:$PATH" \
    ZEROTTS_SERVER_CONFIG=/srv/configs/zerotts_server.toml \
    ZEROTTS_SERVER_HOST=0.0.0.0
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=3 \
    CMD ["python", "-c", "import urllib.request; from zerotts_server.config import load_settings; urllib.request.urlopen(f'http://127.0.0.1:{load_settings().port}/health', timeout=3)"]
CMD ["zerotts-server"]
