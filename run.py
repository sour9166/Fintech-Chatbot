"""Run the FastAPI backend and React Vite frontend concurrently with one command.

Usage:
    python run.py
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ROOT_DIR / "backend"
FRONTEND_DIR = ROOT_DIR / "frontend"


def _find_backend_python() -> str:
    win_venv = BACKEND_DIR / "venv" / "Scripts" / "python.exe"
    if win_venv.exists():
        return str(win_venv)
    unix_venv = BACKEND_DIR / "venv" / "bin" / "python"
    if unix_venv.exists():
        return str(unix_venv)
    return sys.executable


def _find_npm() -> str:
    npm_cmd = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm_cmd:
        raise RuntimeError("npm was not found on PATH. Install Node.js LTS first.")
    return npm_cmd


def _stream_output(proc: subprocess.Popen, prefix: str) -> None:
    if proc.stdout is None:
        return
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            print(f"[{prefix}] {line}", end="", flush=True)
    except Exception:
        pass


def main() -> int:
    backend_python = _find_backend_python()
    npm_cmd = _find_npm()

    backend_env = os.environ.copy()
    backend_env.setdefault("PYTHONUNBUFFERED", "1")

    print("Starting FinBase Customer Support Assistant...", flush=True)
    print("  Backend  -> http://127.0.0.1:8000 (Docs: /docs)", flush=True)
    print("  Frontend -> http://localhost:5173", flush=True)
    print("Press Ctrl+C to stop both servers.\n", flush=True)

    backend_proc = subprocess.Popen(
        [backend_python, "-m", "uvicorn", "app.main:app", "--reload", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(BACKEND_DIR),
        env=backend_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(FRONTEND_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    threads = [
        threading.Thread(target=_stream_output, args=(backend_proc, "BACKEND"), daemon=True),
        threading.Thread(target=_stream_output, args=(frontend_proc, "FRONTEND"), daemon=True),
    ]
    for t in threads:
        t.start()

    def _shutdown(*_args) -> None:
        print("\nShutting down backend and frontend...", flush=True)
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()
        for proc in (frontend_proc, backend_proc):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, _shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _shutdown)

    try:
        while True:
            b_code = backend_proc.poll()
            f_code = frontend_proc.poll()
            if b_code is not None or f_code is not None:
                _shutdown()
                return b_code if b_code is not None else (f_code or 0)
            threading.Event().wait(0.5)
    except KeyboardInterrupt:
        _shutdown()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
