"""Zero-Docker local FastAPI server (SQLite + local disk + in-process worker).

Run with:
    .venv\\Scripts\\python.exe -m apps.local_app
"""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_DIR = ROOT_DIR / ".local"
BIN_DIR = LOCAL_DIR / "bin"
STORAGE_DIR = LOCAL_DIR / "storage"
DB_PATH = LOCAL_DIR / "jobs.db"
INDEX_HTML = Path(__file__).resolve().parent / "api" / "static" / "index.html"

# Prepend project-local binary folder so ffmpeg, ffprobe, and deep-filter.exe resolve without system PATH edits.
if BIN_DIR.exists():
    os.environ["PATH"] = f"{BIN_DIR}{os.pathsep}{os.environ.get('PATH', '')}"
if str(ROOT_DIR / "packages") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "packages"))

from audio_core.enhancers import deepfilternet_enhancer, remote_gpu_enhancer
from audio_core.io import export_with_ffmpeg
from audio_core.pipeline import enhance_file
from audio_core.profiles import PROFILES

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
ALLOWED_MODES = {"fast", "studio"}
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
MAX_DURATION_SECONDS = float(os.environ.get("MAX_DURATION_SECONDS", "3600"))
GPU_ENHANCE_URL = os.environ.get("GPU_ENHANCE_URL", "")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    profile TEXT NOT NULL DEFAULT 'podcast',
    mode TEXT NOT NULL DEFAULT 'fast',
    strength REAL NOT NULL DEFAULT 1.0,
    input_name TEXT NOT NULL,
    output_name TEXT NOT NULL,
    error TEXT
);
"""

_executor = ThreadPoolExecutor(max_workers=2)
_subscribers: dict[str, list[asyncio.Queue[dict[str, object]]]] = {}
_loop: asyncio.AbstractEventLoop | None = None


def _db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _publish(job_id: str, status: str, progress: int, error: str | None = None) -> None:
    with _db() as conn:
        conn.execute(
            "UPDATE jobs SET status = ?, progress = ?, error = ? WHERE id = ?",
            (status, progress, error, job_id),
        )
    event = {"job_id": job_id, "status": status, "progress": progress, "error": error}
    if _loop is not None:
        for q in list(_subscribers.get(job_id, [])):
            _loop.call_soon_threadsafe(q.put_nowait, event)


def _run_job_sync(
    job_id: str,
    src: Path,
    dst: Path,
    profile: str,
    mode: str,
    strength: float,
) -> None:
    try:
        _publish(job_id, "PROCESSING", 5)

        if mode == "studio":
            enhancer = lambda c, sr: remote_gpu_enhancer(c, sr, GPU_ENHANCE_URL)
            chunk_seconds = 3600.0
        else:
            atten_db = 100.0 if strength >= 0.95 else round(8.0 + strength * 42.0, 1)
            enhancer = lambda c, sr: deepfilternet_enhancer(c, sr, atten_lim_db=atten_db)
            chunk_seconds = 45.0

        def on_chunk(done: int, total: int) -> None:
            pct = 10 + int((done / max(total, 1)) * 80)
            _publish(job_id, "PROCESSING", pct)

        enhance_file(
            src,
            dst,
            enhancer=enhancer,
            profile=profile,
            chunk_seconds=chunk_seconds,
            strength=strength,
            allow_wet_dry=False,
            max_duration_seconds=MAX_DURATION_SECONDS,
            on_chunk_done=on_chunk,
        )
        # Also write a browser-universal 16-bit WAV copy of the raw input for A/B playback
        # in browsers that cannot decode AAC/.m4a natively via Web Audio decodeAudioData.
        raw_wav = dst.parent / "raw.wav"
        if src.suffix.lower() != ".wav":
            export_with_ffmpeg(src, raw_wav)
        _publish(job_id, "COMPLETED", 100)
    except Exception as exc:
        _publish(job_id, "FAILED", 0, error=str(exc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _loop
    _loop = asyncio.get_running_loop()
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    with _db() as conn:
        conn.execute(SCHEMA_SQL)
    yield
    _executor.shutdown(wait=False)


app = FastAPI(title="Audio Cleanser (Local Mode)", lifespan=lifespan)


class CreateJobRequest(BaseModel):
    filename: str
    profile: str = "podcast"
    mode: str = "fast"
    strength: float = 1.0


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "mode": "local", "studio_enabled": bool(GPU_ENHANCE_URL)}


@app.get("/profiles")
async def list_profiles() -> list[dict[str, str]]:
    return [
        {"id": p.id, "label": p.label, "description": p.description}
        for p in PROFILES.values()
    ]


@app.post("/jobs")
async def create_job(req: CreateJobRequest, request: Request) -> dict[str, str]:
    ext = Path(req.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}",
        )
    if req.profile not in PROFILES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown profile '{req.profile}'. Allowed: {sorted(PROFILES)}",
        )
    if req.mode not in ALLOWED_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown mode '{req.mode}'. Allowed: {sorted(ALLOWED_MODES)}",
        )
    if req.mode == "studio" and not GPU_ENHANCE_URL:
        raise HTTPException(
            status_code=400,
            detail="Studio mode requires GPU_ENHANCE_URL (e.g., Modal serverless GPU endpoint)",
        )
    if not (0.0 <= req.strength <= 1.0):
        raise HTTPException(status_code=400, detail="strength must be between 0.0 and 1.0")

    job_id = str(uuid.uuid4())
    input_name = f"input{ext}"
    output_name = "enhanced.wav"
    (STORAGE_DIR / job_id).mkdir(parents=True, exist_ok=True)

    with _db() as conn:
        conn.execute(
            "INSERT INTO jobs (id, status, progress, profile, mode, strength, input_name, output_name) "
            "VALUES (?, 'PENDING_UPLOAD', 0, ?, ?, ?, ?, ?)",
            (job_id, req.profile, req.mode, req.strength, input_name, output_name),
        )

    base = str(request.base_url).rstrip("/")
    return {
        "job_id": job_id,
        "profile": req.profile,
        "mode": req.mode,
        "strength": str(req.strength),
        "upload_url": f"{base}/local-files/{job_id}/{input_name}",
        "input_key": f"{job_id}/{input_name}",
        "output_key": f"{job_id}/{output_name}",
    }


def _safe_job_path(job_id: str, filename: str) -> Path:
    # Guard against path traversal on local disk storage.
    if "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(status_code=400, detail="Invalid job ID")
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return STORAGE_DIR / job_id / filename


@app.put("/local-files/{job_id}/{filename}")
async def upload_local_file(job_id: str, filename: str, request: Request) -> dict[str, int]:
    dest = _safe_job_path(job_id, filename)
    if not dest.parent.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    written = 0
    with dest.open("wb") as fh:
        async for chunk in request.stream():
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_UPLOAD_BYTES} byte limit",
                )
            fh.write(chunk)
    return {"bytes": written}


@app.get("/local-files/{job_id}/{filename}")
async def download_local_file(job_id: str, filename: str) -> FileResponse:
    path = _safe_job_path(job_id, filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, media_type="audio/wav", filename=filename)


@app.post("/jobs/{job_id}/start")
async def start_job(job_id: str) -> dict[str, str]:
    with _db() as conn:
        row = conn.execute(
            "SELECT input_name, output_name, profile, mode, strength FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")

    src = _safe_job_path(job_id, row["input_name"])
    dst = _safe_job_path(job_id, row["output_name"])
    if not src.is_file() or src.stat().st_size == 0:
        raise HTTPException(status_code=400, detail="Input file has not been uploaded")

    _publish(job_id, "QUEUED", 0)
    _executor.submit(
        _run_job_sync,
        job_id,
        src,
        dst,
        row["profile"],
        row["mode"],
        float(row["strength"]),
    )
    return {"job_id": job_id, "status": "QUEUED", "profile": row["profile"], "mode": row["mode"]}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict[str, object]:
    with _db() as conn:
        row = conn.execute(
            "SELECT id, status, progress, profile, mode, output_name, error FROM jobs WHERE id = ?",
            (job_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")

    payload: dict[str, object] = {
        "job_id": job_id,
        "status": row["status"],
        "progress": row["progress"],
        "profile": row["profile"],
        "mode": row["mode"],
        "error": row["error"],
    }
    if row["status"] == "COMPLETED":
        base = str(request.base_url).rstrip("/")
        payload["download_url"] = f"{base}/local-files/{job_id}/{row['output_name']}"
        if (STORAGE_DIR / job_id / "raw.wav").is_file():
            payload["raw_url"] = f"{base}/local-files/{job_id}/raw.wav"
    return payload


@app.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    async def event_stream():
        q: asyncio.Queue[dict[str, object]] = asyncio.Queue()
        _subscribers.setdefault(job_id, []).append(q)
        try:
            # Emit current state immediately in case the job already finished before SSE connected.
            with _db() as conn:
                row = conn.execute(
                    "SELECT status, progress, error FROM jobs WHERE id = ?", (job_id,)
                ).fetchone()
            if row and row["status"] in {"COMPLETED", "FAILED"}:
                data = {
                    "job_id": job_id,
                    "status": row["status"],
                    "progress": row["progress"],
                    "error": row["error"],
                }
                yield f"data: {json.dumps(data)}\n\n"
                return

            while True:
                event = await q.get()
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("status") in {"COMPLETED", "FAILED"}:
                    break
        finally:
            subs = _subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)
            if not subs:
                _subscribers.pop(job_id, None)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run("apps.local_app:app", host="127.0.0.1", port=8000, reload=False)
