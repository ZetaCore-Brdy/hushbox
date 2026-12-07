FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl ca-certificates \
    && curl -fsSL https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl -o /usr/local/bin/deep-filter \
    && chmod +x /usr/local/bin/deep-filter \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
COPY packages ./packages
COPY apps ./apps

RUN pip install --no-cache-dir -e .

ENV PYTHONPATH=/app:/app/packages
