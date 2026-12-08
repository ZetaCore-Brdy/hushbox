from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
import redis.asyncio as aioredis
from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from apps.config import s3_client, settings
from audio_core.profiles import PROFILES

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
ALLOWED_MODES = {"fast", "studio"}
INDEX_HTML = Path(__file__).resolve().parent / "static" / "index.html"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    profile TEXT NOT NULL DEFAULT 'podcast',
    mode TEXT NOT NULL DEFAULT 'fast',
    strength REAL NOT NULL DEFAULT 0.8,
    input_key TEXT NOT NULL,
    output_key TEXT NOT NULL,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS profile TEXT NOT NULL DEFAULT 'podcast';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'fast';
ALTER TABLE jobs ADD COLUMN IF NOT EXISTS strength REAL NOT NULL DEFAULT 0.8;
"""


from botocore.exceptions import ClientError


def _init_db() -> None:
    # shortcut: inline DDL on startup for MVP; switch to Alembic migrations before production schema changes.
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(SCHEMA_SQL)


def _init_storage() -> None:
    s3 = s3_client()
    try:
        s3.head_bucket(Bucket=settings.s3_bucket)
    except ClientError:
        s3.create_bucket(Bucket=settings.s3_bucket)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _init_db()
    _init_storage()
    app.state.arq = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    app.state.redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    try:
        yield
    finally:
        await app.state.arq.close()
        await app.state.redis.aclose()


app = FastAPI(title="Audio Cleanser API", lifespan=lifespan)

cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class CreateJobRequest(BaseModel):
    filename: str
    profile: str = "podcast"
    mode: str = "fast"
    strength: float = 0.8


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health() -> dict[str, object]:
    return {"status": "ok", "studio_enabled": bool(settings.gpu_enhance_url)}


@app.get("/profiles")
async def list_profiles() -> list[dict[str, str]]:
    return [
        {"id": p.id, "label": p.label, "description": p.description}
        for p in PROFILES.values()
    ]


@app.post("/jobs")
async def create_job(req: CreateJobRequest) -> dict[str, str]:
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
    if req.mode == "studio" and not settings.gpu_enhance_url:
        raise HTTPException(
            status_code=400,
            detail="Studio mode requires GPU_ENHANCE_URL (e.g., Modal serverless GPU endpoint)",
        )
    if not (0.0 <= req.strength <= 1.0):
        raise HTTPException(status_code=400, detail="strength must be between 0.0 and 1.0")

    job_id = str(uuid.uuid4())
    input_key = f"jobs/{job_id}/input{ext}"
    output_key = f"jobs/{job_id}/enhanced.wav"

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(
            "INSERT INTO jobs (id, status, progress, profile, mode, strength, input_key, output_key) VALUES (%s, %s, 0, %s, %s, %s, %s, %s)",
            (job_id, "PENDING_UPLOAD", req.profile, req.mode, req.strength, input_key, output_key),
        )

    upload_url = s3_client(public=True).generate_presigned_url(
        "put_object",
        Params={"Bucket": settings.s3_bucket, "Key": input_key},
        ExpiresIn=900,
    )
    return {
        "job_id": job_id,
        "profile": req.profile,
        "mode": req.mode,
        "strength": str(req.strength),
        "upload_url": upload_url,
        "input_key": input_key,
        "output_key": output_key,
    }


@app.post("/jobs/{job_id}/start")
async def start_job(job_id: str) -> dict[str, str]:
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        row = conn.execute(
            "SELECT input_key, output_key, profile, mode, strength FROM jobs WHERE id = %s",
            (job_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found")

        input_key, output_key, profile, mode, strength = row
        try:
            head = s3_client().head_object(Bucket=settings.s3_bucket, Key=input_key)
        except ClientError as exc:
            raise HTTPException(status_code=400, detail="Input file has not been uploaded") from exc

        size = int(head.get("ContentLength", 0))
        if size <= 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if size > settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File size ({size} bytes) exceeds limit ({settings.max_upload_bytes} bytes)",
            )

        conn.execute(
            "UPDATE jobs SET status = 'QUEUED', updated_at = NOW() WHERE id = %s",
            (job_id,),
        )

    await app.state.arq.enqueue_job(
        "process_audio_job", job_id, input_key, output_key, profile, mode, float(strength)
    )
    return {"job_id": job_id, "status": "QUEUED", "profile": profile, "mode": mode}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, object]:
    with psycopg.connect(settings.database_url) as conn:
        row = conn.execute(
            "SELECT id, status, progress, profile, mode, output_key, error FROM jobs WHERE id = %s",
            (job_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Job not found")

    _, status, progress, profile, mode, output_key, error = row
    payload: dict[str, object] = {
        "job_id": job_id,
        "status": status,
        "progress": progress,
        "profile": profile,
        "mode": mode,
        "error": error,
    }
    if status == "COMPLETED":
        payload["download_url"] = s3_client(public=True).generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.s3_bucket, "Key": output_key},
            ExpiresIn=3600,
        )
    return payload


@app.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    async def event_stream():
        pubsub = app.state.redis.pubsub()
        await pubsub.subscribe(f"job:{job_id}")
        try:
            async for msg in pubsub.listen():
                if msg["type"] != "message":
                    continue
                yield f"data: {msg['data']}\n\n"
                data = json.loads(msg["data"])
                if data.get("status") in {"COMPLETED", "FAILED"}:
                    break
        finally:
            await pubsub.unsubscribe(f"job:{job_id}")
            await pubsub.aclose()

    return StreamingResponse(event_stream(), media_type="text/event-stream")
