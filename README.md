# Audio Cleanser

Solo/MVP speech enhancement pipeline built around **`audio_core`** (DeepFilterNet 3, 48 kHz sample-exact OLA chunking, 4 voice profiles, EBU R128 loudness normalization, and lookahead `-1.5 dBTP` limiting) with a zero-build A/B Web Audio player.

## Option 1: Zero-Docker Local Mode (Windows — ~350 MB total)

No Docker, PostgreSQL, Redis, or MinIO required—uses SQLite, local disk, and portable Windows binaries in `.local/bin/`:

```powershell
# One-time setup (.venv + deep-filter.exe + portable ffmpeg/ffprobe)
powershell -ExecutionPolicy Bypass -File scripts/setup_local.ps1

# Start the app
.\.venv\Scripts\python.exe -m apps.local_app
```

Open **http://localhost:8000** in your browser.

## Option 2: Docker Compose (Cloud-shaped stack)

Runs PostgreSQL, Redis, MinIO (S3/R2-compatible), FastAPI, and an ARQ worker:

```powershell
docker compose up --build -d
```

- Web UI: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- MinIO console: `http://localhost:9001` (`minioadmin` / `minioadmin`)

## Tests

```powershell
# Unit tests (all 7 tests including pyloudnorm)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Live end-to-end smoke test (works against either Local Mode or Docker)
python scripts/smoke_test.py
```
