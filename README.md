# Audio Cleanser (MVP)

Solo/MVP audio enhancement pipeline: **FastAPI + ARQ + PostgreSQL + Redis + MinIO (R2-compatible) + `audio_core`**.

## Layout

- `packages/audio_core/` — Pure DSP pipeline: sample-exact overlapping chunking, raised-cosine overlap-add stitching, DC removal, EBU R128 `-16 LUFS` normalization, `-1 dBTP` true-peak limiting, and FFmpeg canonical I/O.
- `apps/api/main.py` — Stateless control plane: presigned upload/download URLs, job creation, ARQ enqueue, and SSE progress stream.
- `apps/worker/tasks.py` — ARQ CPU worker downloading raw audio, running `audio_core`, and uploading mastered output.
- `docker-compose.yml` — Local PostgreSQL, Redis, MinIO (with 48h TTL bucket), API, and worker.

## Quickstart

```bash
# Run the full local stack
docker compose up --build
```

- API docs: `http://localhost:8000/docs`
- MinIO console: `http://localhost:9001` (`minioadmin` / `minioadmin`)

## Tests

```bash
pip install -e ".[dev]"
pytest
```
