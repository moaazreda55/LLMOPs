FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y build-essential poppler-utils curl && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

COPY pyproject.toml uv.lock ./

RUN uv sync --system

COPY . . 

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]