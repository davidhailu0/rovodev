FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    coreutils \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

WORKDIR /app

COPY pyproject.toml .
RUN uv sync --no-dev --no-cache

COPY env.py agent.py cli.py .

CMD ["uv", "run", "python", "cli.py"]
