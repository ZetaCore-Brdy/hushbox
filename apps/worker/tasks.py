from __future__ import annotations

import json
import tempfile
from pathlib import Path

import psycopg
import redis
from arq.connections import RedisSettings

from apps.config import s3_client, settings
from audio_core.enhancers import deepfilternet_enhancer, remote_gpu_enhancer
from audio_core.pipeline import EnhancerFn, enhance_file, passthrough_enhancer


def _select_enhancer(mode: str, strength: float) -> tuple[EnhancerFn, float, bool]:
    if settings.enhancer_backend == "passthrough":
        return passthrough_enhancer, 45.0, True
    if mode == "studio":
        return (lambda c, sr: remote_gpu_enhancer(c, sr, settings.gpu_enhance_url)), 3600.0, False
    if mode == "fast":
        # Map strength (0.2..1.0) to DeepFilterNet's native attenuation limit (12 dB -> 100 dB)
        # instead of mixing noisy raw audio back in.
        atten_db = 100.0 if strength >= 0.95 else round(8.0 + strength * 42.0, 1)
        return (lambda c, sr: deepfilternet_enhancer(c, sr, atten_lim_db=atten_db)), 45.0, False
    raise ValueError(f"Unknown mode: {mode}")


def _publish_status(
    r: redis.Redis,
    job_id: str,
    status: str,
    progress: int,
    error: str | None = None,
) -> None:
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(
            "UPDATE jobs SET status = %s, progress = %s, error = %s, updated_at = NOW() WHERE id = %s",
            (status, progress, error, job_id),
        )
    r.publish(
        f"job:{job_id}",
        json.dumps({"job_id": job_id, "status": status, "progress": progress, "error": error}),
    )


async def process_audio_job(
    ctx: dict,
    job_id: str,
    input_key: str,
    output_key: str,
    profile: str = "podcast",
    mode: str = "fast",
    strength: float = 0.8,
) -> str:
    del ctx
    r = redis.from_url(settings.redis_url, decode_responses=True)
    s3 = s3_client()

    try:
        _publish_status(r, job_id, "PROCESSING", 5)
        enhancer, chunk_seconds, allow_wet_dry = _select_enhancer(mode, strength)

        with tempfile.TemporaryDirectory(prefix=f"job_{job_id}_") as tmp:
            tmp_dir = Path(tmp)
            src = tmp_dir / Path(input_key).name
            dst = tmp_dir / Path(output_key).name

            s3.download_file(settings.s3_bucket, input_key, str(src))

            def on_chunk(done: int, total: int) -> None:
                pct = 10 + int((done / max(total, 1)) * 80)
                _publish_status(r, job_id, "PROCESSING", pct)

            enhance_file(
                src,
                dst,
                enhancer=enhancer,
                profile=profile,
                chunk_seconds=chunk_seconds,
                strength=strength,
                allow_wet_dry=allow_wet_dry,
                max_duration_seconds=settings.max_duration_seconds,
                on_chunk_done=on_chunk,
            )

            s3.upload_file(str(dst), settings.s3_bucket, output_key)

        _publish_status(r, job_id, "COMPLETED", 100)
        return "COMPLETED"
    except Exception as exc:
        _publish_status(r, job_id, "FAILED", 0, error=str(exc))
        raise
    finally:
        r.close()


class WorkerSettings:
    functions = [process_audio_job]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 2
    job_timeout = 1800
