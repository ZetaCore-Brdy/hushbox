from __future__ import annotations

import boto3
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql://audio:audio@localhost:5432/audio_cleanser"
    redis_url: str = "redis://localhost:6379/0"
    s3_endpoint_url: str = "http://localhost:9000"
    s3_public_endpoint_url: str = ""
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_bucket: str = "audio-cleanser"
    s3_region: str = "auto"
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    max_upload_bytes: int = 100 * 1024 * 1024
    max_duration_seconds: float = 3600.0
    enhancer_backend: str = "deepfilternet"
    gpu_enhance_url: str = ""


settings = Settings()


def s3_client(*, public: bool = False):
    endpoint = (
        settings.s3_public_endpoint_url or settings.s3_endpoint_url
        if public
        else settings.s3_endpoint_url
    )
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
    )
