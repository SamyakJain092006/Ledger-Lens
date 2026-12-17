# ---- build stage: compile the C++ core and install Python deps -------------------
FROM python:3.12-slim AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ cmake ninja-build \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never UV_PYTHON=/usr/local/bin/python3.12 UV_LINK_MODE=copy
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --extra postgres --no-install-project
COPY . .
RUN uv sync --frozen --extra postgres \
 && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DLEDGERLENS_BUILD_TESTS=OFF -DPython_EXECUTABLE=/app/.venv/bin/python \
 && cmake --build build \
 && .venv/bin/ledgerlens train --n 200000 --report-dir /tmp/report

# ---- runtime stage --------------------------------------------------------------------
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends libstdc++6 libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app:app /app/ledgerlens ./ledgerlens
COPY --from=build --chown=app:app /app/.venv ./.venv
COPY --from=build --chown=app:app /app/models ./models
COPY --from=build --chown=app:app /app/pyproject.toml ./
RUN install -d -o app -g app /app/data
USER app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    LEDGERLENS_DB_URL=sqlite:////app/data/ledgerlens.db \
    LEDGERLENS_MODEL_PATH=/app/models/fraud_model.joblib \
    LEDGERLENS_LOG_JSON=true
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "ledgerlens.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
