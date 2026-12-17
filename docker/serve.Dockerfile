FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e .

RUN mkdir -p /app/logs /app/models/serving

ENV MODEL_VERSION=v1.0.0
ENV GIT_SHA=dev
ENV MODEL_PATH=/app/models/serving/best.pt
ENV PRED_LOG=/app/logs/predictions.jsonl

EXPOSE 8000

CMD ["uvicorn", "clmlops.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
