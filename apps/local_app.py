"""Zero-dependency local Audio Cleanser server (Python stdlib + DeepFilterNet 3 + FFmpeg).

Run with:
    python -m apps.local_app
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_DIR = ROOT_DIR / ".local"
BIN_DIR = LOCAL_DIR / "bin"
STORAGE_DIR = LOCAL_DIR / "storage"
INDEX_HTML = Path(__file__).resolve().parent / "api" / "static" / "index.html"

if BIN_DIR.exists():
    os.environ["PATH"] = f"{BIN_DIR}{os.pathsep}{os.environ.get('PATH', '')}"

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))
MAX_DURATION_SECONDS = float(os.environ.get("MAX_DURATION_SECONDS", "3600"))
MAX_KEPT_JOBS = 3

# Natural Broadcast mastering chain (48 kHz voice: rumble cut, chest warmth, mud cut, presence, de-ess, air, smooth compression, soft warmth)
MASTER_FILTERS = (
    "highpass=f=80:poles=2,"
    "equalizer=f=125:t=q:w=1.2:g=1.2,"
    "equalizer=f=280:t=q:w=1.1:g=-2.2,"
    "equalizer=f=3200:t=q:w=1.2:g=1.6,"
    "equalizer=f=6800:t=q:w=2.0:g=-1.5,"
    "highshelf=f=11000:g=1.0,"
    "acompressor=threshold=-20dB:ratio=2.4:attack=10:release=110:makeup=1,"
    "asoftclip=type=tanh:threshold=0.92"
)

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)

_executor = ThreadPoolExecutor(max_workers=2)
_lock = threading.Lock()
_jobs: dict[str, dict[str, object]] = {}
_job_order: list[str] = []
_subscribers: dict[str, list[queue.Queue[dict[str, object]]]] = {}


def _run_cmd(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"{cmd[0]} failed: {detail[-400:]}")
    return res


def _probe_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    m = _DURATION_RE.search(res.stderr or "")
    if not m:
        raise RuntimeError("Could not read audio duration — file may be corrupted or unsupported.")
    h, mn, s = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return h * 3600.0 + mn * 60.0 + s


def _prune_old_jobs() -> None:
    with _lock:
        while len(_job_order) > MAX_KEPT_JOBS:
            old_id = _job_order.pop(0)
            _jobs.pop(old_id, None)
            shutil.rmtree(STORAGE_DIR / old_id, ignore_errors=True)


def _publish(job_id: str, status: str, progress: int, error: str | None = None) -> None:
    event = {"job_id": job_id, "status": status, "progress": progress, "error": error}
    with _lock:
        job = _jobs.get(job_id)
        if job is not None:
            job["status"] = status
            job["progress"] = progress
            job["error"] = error
        subs = list(_subscribers.get(job_id, []))
    for q in subs:
        q.put(event)


def _cleanse_audio(job_id: str, src: Path, dst: Path, strength: float) -> None:
    try:
        _publish(job_id, "PROCESSING", 10)
        duration = _probe_duration(src)
        if duration <= 0 or duration > MAX_DURATION_SECONDS:
            raise ValueError(f"Audio duration ({duration:.1f}s) exceeds limit ({MAX_DURATION_SECONDS:.0f}s)")

        with tempfile.TemporaryDirectory(prefix="cleanser_") as tmp:
            tmp_dir = Path(tmp)
            pre_wav = tmp_dir / "pre.wav"
            df_dir = tmp_dir / "df"
            df_dir.mkdir()
            master_wav = tmp_dir / "master.wav"

            # 1. Canonicalize to 48 kHz mono 16-bit WAV + 50 ms tail pad for DeepFilterNet -D lookahead
            _run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src),
                "-af", "highpass=f=80:poles=2,apad=pad_dur=0.05",
                "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(pre_wav),
            ])
            _publish(job_id, "PROCESSING", 25)

            # 2. DeepFilterNet 3 neural speech denoising
            atten_db = 100.0 if strength >= 0.95 else round(8.0 + strength * 42.0, 1)
            _run_cmd([
                "deep-filter", "-D", "--pf", "--pf-beta", "0.025",
                "-a", f"{atten_db:.1f}", "--min-db-thresh=-20",
                "--output-dir", str(df_dir), str(pre_wav),
            ], timeout=600)
            denoised_wav = df_dir / pre_wav.name
            _publish(job_id, "PROCESSING", 60)

            # 3. Trim 50 ms pad + apply Natural Broadcast mastering chain
            _run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(denoised_wav),
                "-af", f"atrim=0:{duration:.4f},{MASTER_FILTERS}",
                "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(master_wav),
            ])
            _publish(job_id, "PROCESSING", 75)

            # 4. 2-pass EBU R128 loudness normalization (-16 LUFS, -1.5 dBTP)
            p1 = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-i", str(master_wav),
                    "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
                    "-f", "null", "-",
                ],
                capture_output=True, text=True, timeout=180,
            )
            m = _JSON_BLOCK_RE.search(p1.stderr or "")
            if m:
                stats = json.loads(m.group(0))
                ln_filter = (
                    f"loudnorm=I=-16:TP=-1.5:LRA=11:linear=true"
                    f":measured_I={stats['input_i']}:measured_TP={stats['input_tp']}"
                    f":measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}"
                    f":offset={stats['target_offset']}"
                )
            else:
                ln_filter = "loudnorm=I=-16:TP=-1.5:LRA=11"

            _run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(master_wav),
                "-af", ln_filter,
                "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le",
                str(dst),
            ])
            _publish(job_id, "PROCESSING", 90)

        # 5. Convert non-WAV inputs to 16-bit WAV so Raw A/B works in every browser (e.g. .m4a/AAC)
        if src.suffix.lower() != ".wav":
            _run_cmd([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(src), "-c:a", "pcm_s16le", str(dst.parent / "raw.wav"),
            ])

        _publish(job_id, "COMPLETED", 100)
    except Exception as exc:
        _publish(job_id, "FAILED", 0, error=str(exc))


def _safe_job_path(job_id: str, filename: str) -> Path | None:
    if "/" in job_id or "\\" in job_id or ".." in job_id:
        return None
    if Path(filename).name != filename:
        return None
    return STORAGE_DIR / job_id / filename


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        pass  # Keep terminal clean

    def _base_url(self) -> str:
        host = self.headers.get("Host") or "127.0.0.1:8000"
        return f"http://{host}"

    def _send_json(self, payload: dict[str, object], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str, download_name: str | None = None) -> None:
        if not path.is_file():
            self._send_json({"detail": "File not found"}, HTTPStatus.NOT_FOUND)
            return
        size = path.stat().st_size
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with path.open("rb") as fh:
            shutil.copyfileobj(fh, self.wfile)

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/":
            self._send_file(INDEX_HTML, "text/html; charset=utf-8")
            return

        if path == "/health":
            self._send_json({"status": "ok", "mode": "local"})
            return

        if path.startswith("/local-files/"):
            parts = path.removeprefix("/local-files/").split("/", 1)
            if len(parts) != 2:
                self._send_json({"detail": "Invalid path"}, HTTPStatus.BAD_REQUEST)
                return
            file_path = _safe_job_path(parts[0], parts[1])
            if file_path is None:
                self._send_json({"detail": "Invalid path"}, HTTPStatus.BAD_REQUEST)
                return
            self._send_file(file_path, "audio/wav", download_name=parts[1])
            return

        if path.startswith("/jobs/") and path.endswith("/events"):
            job_id = path.removeprefix("/jobs/").removesuffix("/events")
            self._handle_sse(job_id)
            return

        if path.startswith("/jobs/"):
            job_id = path.removeprefix("/jobs/")
            with _lock:
                job = dict(_jobs[job_id]) if job_id in _jobs else None
            if job is None:
                self._send_json({"detail": "Job not found"}, HTTPStatus.NOT_FOUND)
                return
            payload: dict[str, object] = {
                "job_id": job_id,
                "status": job["status"],
                "progress": job["progress"],
                "error": job["error"],
            }
            if job["status"] == "COMPLETED":
                base = self._base_url()
                payload["download_url"] = f"{base}/local-files/{job_id}/{job['output_name']}"
                if (STORAGE_DIR / job_id / "raw.wav").is_file():
                    payload["raw_url"] = f"{base}/local-files/{job_id}/raw.wav"
            self._send_json(payload)
            return

        self._send_json({"detail": "Not found"}, HTTPStatus.NOT_FOUND)

    def _handle_sse(self, job_id: str) -> None:
        q: queue.Queue[dict[str, object]] = queue.Queue()
        with _lock:
            _subscribers.setdefault(job_id, []).append(q)
            existing = dict(_jobs[job_id]) if job_id in _jobs else None

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        try:
            if existing and existing["status"] in {"COMPLETED", "FAILED"}:
                data = {
                    "job_id": job_id,
                    "status": existing["status"],
                    "progress": existing["progress"],
                    "error": existing["error"],
                }
                self.wfile.write(f"data: {json.dumps(data)}\n\n".encode("utf-8"))
                self.wfile.flush()
                return

            while True:
                event = q.get(timeout=600)
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if event.get("status") in {"COMPLETED", "FAILED"}:
                    break
        except (BrokenPipeError, ConnectionResetError, queue.Empty):
            pass
        finally:
            with _lock:
                subs = _subscribers.get(job_id, [])
                if q in subs:
                    subs.remove(q)
                if not subs:
                    _subscribers.pop(job_id, None)

    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path == "/jobs":
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            filename = str(body.get("filename", ""))
            strength = float(body.get("strength", 1.0))
            ext = Path(filename).suffix.lower()

            if ext not in ALLOWED_EXTS:
                self._send_json(
                    {"detail": f"Unsupported extension '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            if not (0.0 <= strength <= 1.0):
                self._send_json({"detail": "strength must be between 0.0 and 1.0"}, HTTPStatus.BAD_REQUEST)
                return

            job_id = str(uuid.uuid4())
            input_name = f"input{ext}"
            output_name = "enhanced.wav"
            (STORAGE_DIR / job_id).mkdir(parents=True, exist_ok=True)

            with _lock:
                _jobs[job_id] = {
                    "id": job_id,
                    "status": "PENDING_UPLOAD",
                    "progress": 0,
                    "strength": strength,
                    "input_name": input_name,
                    "output_name": output_name,
                    "error": None,
                }
                _job_order.append(job_id)
            _prune_old_jobs()

            base = self._base_url()
            self._send_json({
                "job_id": job_id,
                "strength": str(strength),
                "upload_url": f"{base}/local-files/{job_id}/{input_name}",
            })
            return

        if path.startswith("/jobs/") and path.endswith("/start"):
            job_id = path.removeprefix("/jobs/").removesuffix("/start")
            with _lock:
                job = dict(_jobs[job_id]) if job_id in _jobs else None
            if job is None:
                self._send_json({"detail": "Job not found"}, HTTPStatus.NOT_FOUND)
                return

            src = _safe_job_path(job_id, str(job["input_name"]))
            dst = _safe_job_path(job_id, str(job["output_name"]))
            if src is None or dst is None or not src.is_file() or src.stat().st_size == 0:
                self._send_json({"detail": "Input file has not been uploaded"}, HTTPStatus.BAD_REQUEST)
                return

            _publish(job_id, "QUEUED", 0)
            _executor.submit(_cleanse_audio, job_id, src, dst, float(job["strength"]))
            self._send_json({"job_id": job_id, "status": "QUEUED"})
            return

        self._send_json({"detail": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_PUT(self) -> None:
        path = urlparse(self.path).path
        if not path.startswith("/local-files/"):
            self._send_json({"detail": "Not found"}, HTTPStatus.NOT_FOUND)
            return

        parts = path.removeprefix("/local-files/").split("/", 1)
        if len(parts) != 2:
            self._send_json({"detail": "Invalid path"}, HTTPStatus.BAD_REQUEST)
            return

        dest = _safe_job_path(parts[0], parts[1])
        if dest is None or not dest.parent.exists():
            self._send_json({"detail": "Job not found"}, HTTPStatus.NOT_FOUND)
            return

        remaining = int(self.headers.get("Content-Length") or "0")
        if remaining > MAX_UPLOAD_BYTES:
            self._send_json(
                {"detail": f"File exceeds {MAX_UPLOAD_BYTES} byte limit"},
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            )
            return

        written = 0
        with dest.open("wb") as fh:
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                remaining -= len(chunk)

        self._send_json({"bytes": written})


def main() -> None:
    shutil.rmtree(STORAGE_DIR, ignore_errors=True)
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    # Remove legacy SQLite DB if present from older versions
    (LOCAL_DIR / "jobs.db").unlink(missing_ok=True)

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Audio Cleanser running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        _executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
