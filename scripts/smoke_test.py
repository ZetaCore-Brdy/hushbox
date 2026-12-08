"""End-to-end smoke test for the local Docker Compose stack (stdlib + numpy only)."""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import wave

import numpy as np

API_BASE = "http://localhost:8000"
RUN_STUDIO = "--studio" in sys.argv
for arg in sys.argv[1:]:
    if arg.startswith("http"):
        API_BASE = arg


def _make_wav_bytes(seconds: float = 4.0, sr: int = 48000) -> bytes:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    # Quiet 440 Hz tone (~ -34 dBFS) so mastering gain is clearly observable.
    pcm = (0.02 * np.sin(2 * np.pi * 440 * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _http_json(method: str, url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def _check_cors() -> None:
    req = urllib.request.Request(
        f"{API_BASE}/jobs",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
        method="OPTIONS",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        allow_origin = resp.headers.get("Access-Control-Allow-Origin")
        assert allow_origin == "http://localhost:3000", f"Unexpected CORS header: {allow_origin}"
    print("PASS: CORS preflight allowed http://localhost:3000")


def _check_corrupt_rejection() -> None:
    job = _http_json("POST", f"{API_BASE}/jobs", {"filename": "corrupt.wav"})
    job_id = job["job_id"]
    put_req = urllib.request.Request(
        job["upload_url"],
        data=b"not-a-valid-audio-file",
        headers={"Content-Type": "audio/wav"},
        method="PUT",
    )
    with urllib.request.urlopen(put_req, timeout=30) as resp:
        assert resp.status in (200, 204)

    _http_json("POST", f"{API_BASE}/jobs/{job_id}/start")
    with urllib.request.urlopen(f"{API_BASE}/jobs/{job_id}/events", timeout=60) as resp:
        for raw_line in resp:
            line = raw_line.decode().strip()
            if not line.startswith("data:"):
                continue
            event = json.loads(line.removeprefix("data:").strip())
            if event["status"] == "FAILED":
                assert "Invalid media file" in (event.get("error") or ""), event
                print(f"PASS: corrupt media rejected ({event['error']})")
                return
            if event["status"] == "COMPLETED":
                raise AssertionError("Corrupt media should not have completed")
    raise AssertionError("SSE stream ended before FAILED event")


def _check_ui_and_storage_cors(is_local: bool) -> None:
    with urllib.request.urlopen(f"{API_BASE}/", timeout=15) as resp:
        html = resp.read().decode()
        assert resp.status == 200 and "Audio Cleanser" in html
    print("PASS: GET / serves A/B web player")

    if is_local:
        print("PASS: Local mode uses same-origin storage (no MinIO CORS needed)")
        return

    job = _http_json("POST", f"{API_BASE}/jobs", {"filename": "cors-check.wav"})
    pre = urllib.request.Request(
        job["upload_url"],
        headers={
            "Origin": API_BASE,
            "Access-Control-Request-Method": "PUT",
            "Access-Control-Request-Headers": "content-type",
        },
        method="OPTIONS",
    )
    with urllib.request.urlopen(pre, timeout=15) as resp:
        allow_origin = resp.headers.get("Access-Control-Allow-Origin")
        assert allow_origin in ("*", API_BASE), f"Unexpected MinIO CORS header: {allow_origin}"
    print(f"PASS: MinIO browser CORS preflight allowed ({allow_origin})")


def _check_profiles() -> None:
    profiles = _http_json("GET", f"{API_BASE}/profiles")
    ids = {p["id"] for p in profiles}
    assert ids == {"podcast", "storyteller", "trailer", "product_demo"}, ids
    print(f"PASS: GET /profiles returned {sorted(ids)}")


def main() -> None:
    health = _http_json("GET", f"{API_BASE}/health")
    assert health.get("status") == "ok", f"Unexpected health response: {health}"
    is_local = health.get("mode") == "local"

    _check_ui_and_storage_cors(is_local)
    _check_profiles()
    if not is_local:
        _check_cors()
    _check_corrupt_rejection()

    mode = "studio" if RUN_STUDIO else "fast"
    duration = 2.0 if RUN_STUDIO else 4.0
    job = _http_json(
        "POST",
        f"{API_BASE}/jobs",
        {"filename": "smoke.wav", "profile": "trailer", "mode": mode},
    )
    assert job.get("profile") == "trailer" and job.get("mode") == mode, job
    job_id = job["job_id"]
    print(f"Created job {job_id} (mode={mode})")

    wav_bytes = _make_wav_bytes(seconds=duration)
    put_req = urllib.request.Request(
        job["upload_url"],
        data=wav_bytes,
        headers={"Content-Type": "audio/wav"},
        method="PUT",
    )
    with urllib.request.urlopen(put_req, timeout=30) as resp:
        assert resp.status in (200, 204), f"Upload failed: HTTP {resp.status}"
    print(f"Uploaded {len(wav_bytes)} bytes via presigned URL")

    _http_json("POST", f"{API_BASE}/jobs/{job_id}/start")
    print("Started job, streaming SSE events...")

    with urllib.request.urlopen(f"{API_BASE}/jobs/{job_id}/events", timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode().strip()
            if not line.startswith("data:"):
                continue
            event = json.loads(line.removeprefix("data:").strip())
            print(f"  status={event['status']} progress={event['progress']}%")
            if event["status"] == "FAILED":
                raise RuntimeError(f"Job failed: {event.get('error')}")
            if event["status"] == "COMPLETED":
                break

    final = _http_json("GET", f"{API_BASE}/jobs/{job_id}")
    assert final["status"] == "COMPLETED" and "download_url" in final, final

    with urllib.request.urlopen(final["download_url"], timeout=30) as resp:
        out_bytes = resp.read()
    assert len(out_bytes) > 44 and out_bytes[:4] == b"RIFF", "Downloaded file is not a valid WAV"
    print(f"PASS: downloaded {len(out_bytes)} bytes of mastered WAV")


if __name__ == "__main__":
    main()
